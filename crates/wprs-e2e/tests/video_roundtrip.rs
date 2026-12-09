// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Cross-crate video encode (`wprsd`) -> decode (`wprsc`) & offline replay
//! (`wprs-replay`) roundtrip tests.

#[cfg(test)]
mod tests {
    #[cfg(feature = "av1")]
    use std::io::Cursor;

    #[cfg(feature = "av1")]
    use wprs_proto::serialization::ClientId;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::VideoCodec;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::VideoColorSpace;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::VideoFrame;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::framing::TileCacheConfig;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::wayland::BufferFormat;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::wayland::BufferMetadata;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::wayland::WlSurfaceId;
    #[cfg(feature = "av1")]
    use wprs_proto::wire_trace::WIRE_TRACE_VERSION;
    #[cfg(feature = "av1")]
    use wprs_proto::wire_trace::WireTraceHeader;
    #[cfg(feature = "av1")]
    use wprs_proto::wire_trace::WireTraceReader;
    #[cfg(feature = "av1")]
    use wprs_proto::wire_trace::WireTraceRecord;
    #[cfg(feature = "av1")]
    use wprs_proto::wire_trace::WireTraceWriter;
    #[cfg(feature = "av1")]
    use wprs_replay::ReplayConfig;
    #[cfg(feature = "av1")]
    use wprs_replay::ReplayedFrameKind;
    #[cfg(feature = "av1")]
    use wprs_replay::WireTraceReplayer;
    use wprsc::video::bilinear_upscale_bgra;
    #[cfg(feature = "av1")]
    use wprsc::video::rav1d_dec::Av1Decoder;
    use wprsd::video::box_downscale_2x_bgra;
    #[cfg(feature = "av1")]
    use wprsd::video::svt_av1::Av1Encoder;
    #[cfg(feature = "av1")]
    use wprsd::video::svt_av1::Av1EncoderConfig;

    fn triangle_wave(v: usize) -> u8 {
        let phase = v % 510;
        if phase <= 255 {
            phase as u8
        } else {
            (510 - phase) as u8
        }
    }

    fn make_gradient_bgra(width: usize, height: usize, stride: usize, frame_idx: usize) -> Vec<u8> {
        let mut buf = vec![0u8; height * stride];
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 4;
                let b = triangle_wave(x * 240 / width.max(1) + frame_idx * 11);
                let g = triangle_wave(y * 240 / height.max(1) + frame_idx * 7);
                let r = triangle_wave((x + y) * 180 / (width + height).max(1) + frame_idx * 13);
                buf[off] = b;
                buf[off + 1] = g;
                buf[off + 2] = r;
                buf[off + 3] = 0xFF;
            }
        }
        buf
    }

    fn psnr_bgra(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> f64 {
        let mut sse = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                let ao = y * a_stride + x * 4;
                let bo = y * b_stride + x * 4;
                for c in 0..3 {
                    let diff = f64::from(a[ao + c]) - f64::from(b[bo + c]);
                    sse += diff * diff;
                }
            }
        }
        let samples = (w * h * 3) as f64;
        let mse = sse / samples;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn test_box_downscale_2x_and_bilinear_upscale() {
        let w = 64u32;
        let h = 48u32;
        let stride = (w as usize) * 4 + 16;
        let src = make_gradient_bgra(w as usize, h as usize, stride, 1);

        let mut down = Vec::new();
        let (dw, dh) = box_downscale_2x_bgra(&src, stride, w, h, &mut down);
        assert_eq!((dw, dh), (32, 24));
        assert!(down.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));

        let dst_stride = (w as usize) * 4 + 32;
        let mut up = vec![0u8; (h as usize) * dst_stride];
        bilinear_upscale_bgra(&down, (dw as usize) * 4, dw, dh, &mut up, dst_stride, w, h);
        for y in 0..h as usize {
            for x in 0..w as usize {
                assert_eq!(up[y * dst_stride + x * 4 + 3], 0xFF);
            }
        }
        let psnr = psnr_bgra(&src, stride, &up, dst_stride, w as usize, h as usize);
        assert!(
            psnr > 40.0,
            "expected high PSNR on smooth gradient, got {psnr:.2} dB"
        );

        let ow = 65u32;
        let oh = 49u32;
        let ostride = (ow as usize) * 4;
        let osrc = make_gradient_bgra(ow as usize, oh as usize, ostride, 2);
        let (odw, odh) = box_downscale_2x_bgra(&osrc, ostride, ow, oh, &mut down);
        assert_eq!((odw, odh), (32, 24));
        let mut oup = vec![0u8; (oh as usize) * ostride];
        bilinear_upscale_bgra(
            &down,
            (odw as usize) * 4,
            odw,
            odh,
            &mut oup,
            ostride,
            ow,
            oh,
        );
        assert!(oup.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));
        let opsnr = psnr_bgra(&osrc, ostride, &oup, ostride, ow as usize, oh as usize);
        assert!(
            opsnr > 35.0,
            "expected high PSNR on odd smooth gradient, got {opsnr:.2} dB"
        );
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_svt_av1_rav1d_roundtrip_1080p_and_dynamic_bitrate() {
        let w = 1920u32;
        let h = 1080u32;
        let stride = (w as usize) * 4;
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: w,
            height: h,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 4_000,
            preset: 11,
            max_threads: 4,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let mut dec = Av1Decoder::new(4).unwrap();

        let dst_stride = stride + 64;
        let mut decoded = vec![0u8; (h as usize) * dst_stride];

        for i in 0..6usize {
            let src = make_gradient_bgra(w as usize, h as usize, stride, i);
            let bitrate_kbps = if i >= 3 { 8_000 } else { 4_000 };
            let pkt = enc.encode_bgra(&src, stride, i == 0, bitrate_kbps).unwrap();
            assert!(!pkt.data.is_empty());
            if i == 0 {
                assert!(pkt.is_keyframe);
            } else {
                assert!(!pkt.is_keyframe);
            }
            assert_eq!(enc.current_bitrate_kbps(), bitrate_kbps);

            dec.decode_to_bgra(
                &pkt.data,
                w,
                h,
                VideoColorSpace::Bt709Full,
                &mut decoded,
                dst_stride,
                w,
                h,
            )
            .unwrap();

            let psnr = psnr_bgra(&src, stride, &decoded, dst_stride, w as usize, h as usize);
            assert!(
                psnr > 32.0,
                "frame {i}: expected PSNR > 32 dB on 1080p AV1 roundtrip, got {psnr:.2} dB"
            );
            for y in (0..h as usize).step_by(97) {
                for x in (0..w as usize).step_by(131) {
                    assert_eq!(decoded[y * dst_stride + x * 4 + 3], 0xFF);
                }
            }
        }
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_svt_av1_rav1d_roundtrip_odd_dims_and_downscale_upscale() {
        let ow = 321u32;
        let oh = 243u32;
        let ostride = (ow as usize) * 4;
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: ow,
            height: oh,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 2_000,
            preset: 12,
            max_threads: 1,
            color_space: VideoColorSpace::Bt709Limited,
        })
        .unwrap();
        let mut dec = Av1Decoder::new(2).unwrap();
        let mut decoded = vec![0u8; (oh as usize) * ostride];

        for i in 0..3usize {
            let src = make_gradient_bgra(ow as usize, oh as usize, ostride, i);
            let pkt = enc.encode_bgra(&src, ostride, i == 0, 2_000).unwrap();
            dec.decode_to_bgra(
                &pkt.data,
                ow,
                oh,
                VideoColorSpace::Bt709Limited,
                &mut decoded,
                ostride,
                ow,
                oh,
            )
            .unwrap();
            let psnr = psnr_bgra(&src, ostride, &decoded, ostride, ow as usize, oh as usize);
            assert!(
                psnr > 30.0,
                "odd dim frame {i}: expected PSNR > 30 dB, got {psnr:.2} dB"
            );
        }

        let dw = 640u32;
        let dh = 360u32;
        let dstride = (dw as usize) * 4;
        let src = make_gradient_bgra(dw as usize, dh as usize, dstride, 5);
        let mut down = Vec::new();
        let (ew, eh) = box_downscale_2x_bgra(&src, dstride, dw, dh, &mut down);
        assert_eq!((ew, eh), (320, 180));

        let mut enc2 = Av1Encoder::new(Av1EncoderConfig {
            width: ew,
            height: eh,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 2_000,
            preset: 11,
            max_threads: 2,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let pkt = enc2
            .encode_bgra(&down, (ew as usize) * 4, true, 2_000)
            .unwrap();
        let mut dec2 = Av1Decoder::new(2).unwrap();
        let out_stride = dstride + 64;
        let mut upscaled = vec![0u8; (dh as usize) * out_stride];
        dec2.decode_to_bgra(
            &pkt.data,
            ew,
            eh,
            VideoColorSpace::Bt709Full,
            &mut upscaled,
            out_stride,
            dw,
            dh,
        )
        .unwrap();
        let psnr = psnr_bgra(
            &src,
            dstride,
            &upscaled,
            out_stride,
            dw as usize,
            dh as usize,
        );
        assert!(
            psnr > 30.0,
            "downscale->AV1->upscale expected PSNR > 30 dB, got {psnr:.2} dB"
        );
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_video_frame_replay_roundtrip() {
        let hdr = WireTraceHeader {
            version: WIRE_TRACE_VERSION,
            flags: 0,
            start_unix_ns: 1_700_000_000_123_456_789,
            tile_cache_l1_bytes: 32 * 1024 * 1024,
            tile_cache_l2_config: TileCacheConfig::from_l2_bytes(16 * 1024 * 1024),
            schema_hash: "0123456789abcdef".to_string(),
            build_version: "0.1.0".to_string(),
            simd_tier: "avx2+aes".to_string(),
        };
        let meta = BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format: BufferFormat::Xrgb8888,
        };

        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: 128,
            height: 128,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 1000,
            preset: 11,
            max_threads: 2,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let src = make_gradient_bgra(128, 128, 128 * 4, 15);
        let payload = enc.encode_bgra(&src, 128 * 4, true, 1000).unwrap().data;

        let frame = VideoFrame {
            frame_seq: 1,
            client: ClientId(1),
            surface: WlSurfaceId(9),
            metadata: meta,
            codec: VideoCodec::Av1,
            color_space: VideoColorSpace::Bt709Full,
            encoded_width: 128,
            encoded_height: 128,
            is_keyframe: true,
            payload,
        };
        let wire_bytes = frame.wire_bytes();

        let mut raw = Vec::new();
        let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
        writer
            .write_record(&WireTraceRecord::VideoFrame {
                timestamp_ns: 1234,
                wire_bytes,
                frame,
            })
            .unwrap();
        writer.flush().unwrap();

        let mut reader = WireTraceReader::new(Cursor::new(&raw)).unwrap();
        let mut replayer = WireTraceReplayer::new(
            reader.header().clone(),
            ReplayConfig {
                threads: Some(1),
                tile_cache_l1_bytes: None,
            },
        )
        .unwrap();

        let mut count = 0u64;
        let stats = replayer
            .replay_frames(&mut reader, |rf| {
                assert_eq!(rf.kind, ReplayedFrameKind::Video);
                assert_eq!(rf.pixels.len(), 128 * 128 * 4);
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(stats.video_frames, 1);
        assert_eq!(stats.per_tile_counts.av1, 1);
    }
}
