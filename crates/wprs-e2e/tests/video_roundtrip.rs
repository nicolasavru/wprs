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
    use wprs_protocol::serialization::ClientId;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::VideoCodec;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::VideoColorSpace;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::VideoFrame;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::framing::TileCacheConfig;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::wayland::BufferFormat;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::wayland::BufferMetadata;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::wayland::WlSurfaceId;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::WIRE_TRACE_VERSION;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::WireTraceHeader;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::WireTraceReader;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::WireTraceRecord;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::WireTraceWriter;
    #[cfg(feature = "av1")]
    use wprs_protocol::wire_trace::encode_surface_seed_bgra;
    #[cfg(feature = "av1")]
    use wprs_replay::ReplayConfig;
    #[cfg(feature = "av1")]
    use wprs_replay::ReplayedFrameKind;
    #[cfg(feature = "av1")]
    use wprs_replay::WireTraceReplayer;
    use wprsc::video::bilinear_upscale_bgra;
    #[cfg(feature = "av1")]
    use wprsc::video::rav1d_dec::Av1Decoder;
    #[cfg(feature = "av1")]
    use wprsc::video::rav1d_dec::choose_rav1d_threads;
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
                pkt.data,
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
                pkt.data,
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
            pkt.data,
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
            dst_x: 0,
            dst_y: 0,
            dst_width: 128,
            dst_height: 128,
            encoded_width: 128,
            encoded_height: 128,
            is_keyframe: true,
            capture_ts_us: 0,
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

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_svt_av1_rav1d_subrect_compositing_and_forced_keyframe() {
        let canvas_w = 384usize;
        let canvas_h = 320usize;
        let canvas_stride = canvas_w * 4;
        let mut background = vec![0u8; canvas_h * canvas_stride];
        for y in 0..canvas_h {
            for x in 0..canvas_w {
                let off = y * canvas_stride + x * 4;
                background[off] = ((x * 5 + y * 3) & 0xFF) as u8;
                background[off + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
                background[off + 2] = ((x + y * 13 + 17) & 0xFF) as u8;
                background[off + 3] = 0xFF;
            }
        }

        // Cover top-left, interior, and bottom-right (tight trailing slice) at
        // both 1:1 native and 2x downscale -> AV1 -> 2x upscale (64x64 min AV1).
        let cases = [
            (0usize, 0usize, 128usize, 128usize, false),
            (128, 96, 128, 128, false),
            (canvas_w - 128, canvas_h - 128, 128, 128, false),
            (0, 0, 128, 128, true),
            (canvas_w - 128, canvas_h - 128, 128, 128, true),
        ];

        for (dst_x, dst_y, dst_w, dst_h, downscale_2x) in cases {
            let (enc_w, enc_h) = if downscale_2x {
                ((dst_w / 2) as u32, (dst_h / 2) as u32)
            } else {
                (dst_w as u32, dst_h as u32)
            };
            let mut enc = Av1Encoder::new(Av1EncoderConfig {
                width: enc_w,
                height: enc_h,
                fps_num: 30,
                fps_den: 1,
                target_bitrate_kbps: 2_000,
                preset: 12,
                max_threads: 2,
                color_space: VideoColorSpace::Bt709Full,
            })
            .unwrap();
            let mut dec = Av1Decoder::new(2).unwrap();
            let mut down = Vec::new();
            let mut dst_canvas = background.clone();

            // Encode keyframe (0), P-frame (1), then forced mid-stream keyframe (2)
            // decoded by a freshly-created decoder (verifying seamless recovery
            // after an intervening speshka UI frame).
            for frame_idx in 0..3usize {
                let mut src_canvas = background.clone();
                let patch = make_gradient_bgra(dst_w, dst_h, dst_w * 4, frame_idx * 3 + 1);
                for y in 0..dst_h {
                    let s_off = y * dst_w * 4;
                    let d_off = (dst_y + y) * canvas_stride + dst_x * 4;
                    src_canvas[d_off..d_off + dst_w * 4]
                        .copy_from_slice(&patch[s_off..s_off + dst_w * 4]);
                }

                let offset = dst_y * canvas_stride + dst_x * 4;
                let force_keyframe = frame_idx == 0 || frame_idx == 2;
                let pkt = if downscale_2x {
                    let (dw, dh) = box_downscale_2x_bgra(
                        &src_canvas[offset..],
                        canvas_stride,
                        dst_w as u32,
                        dst_h as u32,
                        &mut down,
                    );
                    assert_eq!((dw, dh), (enc_w, enc_h));
                    enc.encode_bgra(&down, (dw as usize) * 4, force_keyframe, 2_000)
                        .unwrap()
                } else {
                    enc.encode_bgra(&src_canvas[offset..], canvas_stride, force_keyframe, 2_000)
                        .unwrap()
                };
                if force_keyframe {
                    assert!(
                        pkt.is_keyframe,
                        "expected keyframe on frame {frame_idx} for ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x})"
                    );
                }
                if frame_idx == 2 {
                    dec = Av1Decoder::new(2).unwrap();
                }

                dec.decode_to_bgra(
                    pkt.data,
                    enc_w,
                    enc_h,
                    VideoColorSpace::Bt709Full,
                    &mut dst_canvas[offset..],
                    canvas_stride,
                    dst_w as u32,
                    dst_h as u32,
                )
                .unwrap();

                // Surrounding pixels outside the sub-rect must stay 100% bit-exact.
                for y in 0..canvas_h {
                    for x in 0..canvas_w {
                        let inside =
                            x >= dst_x && x < dst_x + dst_w && y >= dst_y && y < dst_y + dst_h;
                        if !inside {
                            let off = y * canvas_stride + x * 4;
                            assert_eq!(
                                &dst_canvas[off..off + 4],
                                &background[off..off + 4],
                                "pixel ({x},{y}) outside ({dst_x},{dst_y},{dst_w}x{dst_h}) corrupted"
                            );
                        }
                    }
                }

                // Inside sub-rect (including the bottom 2 rows of a tight bottom-right
                // slice!) must match the source gradient with high PSNR.
                let psnr = psnr_bgra(
                    &src_canvas[offset..],
                    canvas_stride,
                    &dst_canvas[offset..],
                    canvas_stride,
                    dst_w,
                    dst_h,
                );
                assert!(
                    psnr > 28.0,
                    "sub-rect ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x}) frame {frame_idx}: PSNR {psnr:.2} dB"
                );
                let bottom_off = (dst_y + dst_h - 2) * canvas_stride + dst_x * 4;
                let bottom_psnr = psnr_bgra(
                    &src_canvas[bottom_off..],
                    canvas_stride,
                    &dst_canvas[bottom_off..],
                    canvas_stride,
                    dst_w,
                    2,
                );
                assert!(
                    bottom_psnr > 26.0,
                    "bottom 2 rows of ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x}) frame {frame_idx}: PSNR {bottom_psnr:.2} dB"
                );
            }
        }
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_video_frame_subrect_replay_roundtrip() {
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
        let canvas_w = 256usize;
        let canvas_h = 256usize;
        let stride = canvas_w * 4;
        let meta = BufferMetadata {
            width: canvas_w as i32,
            height: canvas_h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let mut seed_bgra = vec![0u8; canvas_h * stride];
        for y in 0..canvas_h {
            for x in 0..canvas_w {
                let off = y * stride + x * 4;
                seed_bgra[off] = ((x * 3 + 11) & 0xFF) as u8;
                seed_bgra[off + 1] = ((y * 5 + 23) & 0xFF) as u8;
                seed_bgra[off + 2] = (((x ^ y) * 7) & 0xFF) as u8;
                seed_bgra[off + 3] = 0xFF;
            }
        }

        let (dst_x, dst_y, dst_w, dst_h) = (128usize, 128usize, 128usize, 128usize);
        let patch = make_gradient_bgra(dst_w, dst_h, dst_w * 4, 7);
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: dst_w as u32,
            height: dst_h as u32,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 1_500,
            preset: 12,
            max_threads: 2,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let payload = enc
            .encode_bgra(&patch, dst_w * 4, true, 1_500)
            .unwrap()
            .data;
        let frame = VideoFrame {
            frame_seq: 2,
            client: ClientId(1),
            surface: WlSurfaceId(9),
            metadata: meta,
            codec: VideoCodec::Av1,
            color_space: VideoColorSpace::Bt709Full,
            dst_x: dst_x as u32,
            dst_y: dst_y as u32,
            dst_width: dst_w as u32,
            dst_height: dst_h as u32,
            encoded_width: dst_w as u32,
            encoded_height: dst_h as u32,
            is_keyframe: true,
            capture_ts_us: 0,
            payload,
        };
        let wire_bytes = frame.wire_bytes();

        // Missing prior SurfaceSeed/full frame must be rejected cleanly.
        let mut unseeded = WireTraceReplayer::new(
            hdr.clone(),
            ReplayConfig {
                threads: Some(1),
                tile_cache_l1_bytes: None,
            },
        )
        .unwrap();
        let err = unseeded
            .replay_record(
                WireTraceRecord::VideoFrame {
                    timestamp_ns: 100,
                    wire_bytes,
                    frame: frame.clone(),
                },
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("prior full frame or SurfaceSeed"),
            "unexpected error: {err:#}"
        );

        let mut raw = Vec::new();
        let mut writer = WireTraceWriter::new(&mut raw, &hdr).unwrap();
        writer
            .write_record(&WireTraceRecord::SurfaceSeed {
                timestamp_ns: 1000,
                client: ClientId(1),
                surface: WlSurfaceId(9),
                metadata: meta,
                zstd_bgra: encode_surface_seed_bgra(&seed_bgra).unwrap(),
            })
            .unwrap();
        writer
            .write_record(&WireTraceRecord::VideoFrame {
                timestamp_ns: 2000,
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
        let mut replayed = Vec::new();
        let stats = replayer
            .replay_frames(&mut reader, |rf| {
                assert_eq!(rf.kind, ReplayedFrameKind::Video);
                replayed = rf.pixels.to_vec();
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.surface_seeds, 1);
        assert_eq!(stats.video_frames, 1);
        assert_eq!(replayed.len(), canvas_h * stride);
        for y in 0..canvas_h {
            for x in 0..canvas_w {
                if !(x >= dst_x && x < dst_x + dst_w && y >= dst_y && y < dst_y + dst_h) {
                    let off = y * stride + x * 4;
                    assert_eq!(
                        &replayed[off..off + 4],
                        &seed_bgra[off..off + 4],
                        "replayed pixel ({x},{y}) outside sub-rect must stay bit-exact"
                    );
                }
            }
        }
        let sub_off = dst_y * stride + dst_x * 4;
        let psnr = psnr_bgra(
            &patch,
            dst_w * 4,
            &replayed[sub_off..],
            stride,
            dst_w,
            dst_h,
        );
        assert!(
            psnr > 28.0,
            "replayed sub-rect VideoFrame PSNR must be > 28 dB, got {psnr:.2} dB"
        );
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_rav1d_pending_data_overflow_errors_without_panic_on_reuse() {
        let w = 64u32;
        let h = 64u32;
        let stride = (w as usize) * 4;
        let src = make_gradient_bgra(w as usize, h as usize, stride, 3);
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: w,
            height: h,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 1_000,
            preset: 12,
            max_threads: 1,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let keyframe = enc.encode_bgra(&src, stride, true, 1_000).unwrap();
        assert!(keyframe.is_keyframe);

        let mut overloaded = Vec::with_capacity(keyframe.data.len() * 20);
        for _ in 0..20 {
            overloaded.extend_from_slice(&keyframe.data);
        }

        let mut dec = Av1Decoder::new(1).unwrap();
        let mut decoded = vec![0u8; (h as usize) * stride];
        dec.decode_to_bgra(
            overloaded,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut decoded,
            stride,
            w,
            h,
        )
        .unwrap();

        let err = dec.decode_to_bgra(
            keyframe.data.clone(),
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut decoded,
            stride,
            w,
            h,
        );
        assert!(
            err.is_err(),
            "exceeding decode pump limit with lingering pending_data must fail"
        );

        dec.decode_to_bgra(
            keyframe.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut decoded,
            stride,
            w,
            h,
        )
        .unwrap();
        let psnr = psnr_bgra(&src, stride, &decoded, stride, w as usize, h as usize);
        assert!(
            psnr > 30.0,
            "reused Av1Decoder after pending_data reset expected PSNR > 30 dB, got {psnr:.2} dB"
        );
    }

    #[cfg(feature = "av1")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_svt_av1_rtc_m7_m8_dynamic_fps_preset_and_bitrate_drop_recreate() {
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let mut cfg = Av1EncoderConfig {
            width: w,
            height: h,
            fps_num: 60,
            fps_den: 1,
            target_bitrate_kbps: 20_000,
            preset: 8,
            max_threads: 8,
            color_space: VideoColorSpace::Bt709Full,
        };
        let mut enc = Av1Encoder::new(cfg).unwrap();
        assert_eq!(enc.level_of_parallelism(), 1);
        assert_eq!(enc.initial_preset(), 8);
        assert_eq!(enc.preset(), 8);
        let mut dec = Av1Decoder::new(choose_rav1d_threads(w, h, 8)).unwrap();
        let mut out = vec![0u8; (h as usize) * stride];

        let f0 = make_gradient_bgra(w as usize, h as usize, stride, 0);
        let p0 = enc
            .encode_bgra_with_params(&f0, stride, true, 20_000, 60, 1, 8)
            .unwrap();
        assert!(p0.is_keyframe);
        assert_eq!(enc.recreate_count(), 0);
        dec.decode_to_bgra(
            p0.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut out,
            stride,
            w,
            h,
        )
        .unwrap();

        cfg.target_bitrate_kbps = 10_000;
        cfg.fps_num = 20;
        cfg.preset = 12;
        assert!(enc.matches_config(&cfg));
        let f1 = make_gradient_bgra(w as usize, h as usize, stride, 1);
        let p1 = enc
            .encode_bgra_with_params(&f1, stride, false, 10_000, 20, 1, 12)
            .unwrap();
        assert!(!p1.is_keyframe);
        assert_eq!(enc.recreate_count(), 0);
        assert_eq!(enc.fps(), (20, 1));
        assert_eq!(enc.preset(), 12);
        assert_eq!(enc.initial_preset(), 8);
        dec.decode_to_bgra(
            p1.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut out,
            stride,
            w,
            h,
        )
        .unwrap();

        cfg.fps_num = 30;
        cfg.preset = 9;
        assert!(enc.matches_config(&cfg));
        let f2 = make_gradient_bgra(w as usize, h as usize, stride, 2);
        let p2 = enc
            .encode_bgra_with_params(&f2, stride, false, 10_000, 30, 1, 9)
            .unwrap();
        assert!(!p2.is_keyframe);
        assert_eq!(enc.recreate_count(), 0);
        assert_eq!(enc.fps(), (30, 1));
        assert_eq!(enc.preset(), 9);
        dec.decode_to_bgra(
            p2.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut out,
            stride,
            w,
            h,
        )
        .unwrap();

        cfg.preset = 7;
        assert!(!enc.matches_config(&cfg));
        let f3 = make_gradient_bgra(w as usize, h as usize, stride, 3);
        let p3 = enc
            .encode_bgra_with_params(&f3, stride, false, 10_000, 30, 1, 7)
            .unwrap();
        assert!(p3.is_keyframe);
        assert_eq!(enc.recreate_count(), 1);
        assert_eq!(enc.initial_preset(), 7);
        assert_eq!(enc.preset(), 7);
        dec.decode_to_bgra(
            p3.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut out,
            stride,
            w,
            h,
        )
        .unwrap();

        cfg.target_bitrate_kbps = 4_000;
        assert!(!enc.matches_config(&cfg));
        let f4 = make_gradient_bgra(w as usize, h as usize, stride, 4);
        let p4 = enc
            .encode_bgra_with_params(&f4, stride, false, 4_000, 30, 1, 7)
            .unwrap();
        assert!(p4.is_keyframe);
        assert_eq!(enc.recreate_count(), 2);
        assert_eq!(enc.current_bitrate_kbps(), 4_000);
        dec.decode_to_bgra(
            p4.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut out,
            stride,
            w,
            h,
        )
        .unwrap();

        cfg.preset = 6;
        assert!(Av1Encoder::new(cfg).is_err());
    }
}
