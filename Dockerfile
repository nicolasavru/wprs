# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

ARG BASE_IMAGE=debian:trixie

FROM ${BASE_IMAGE}

ARG TARGETARCH

RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    nasm_pkg=""; \
    if [ "${arch}" = "amd64" ]; then \
        nasm_pkg="nasm"; \
    fi; \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        debhelper \
        dpkg-dev \
        libwayland-dev \
        libxkbcommon-dev \
        pkg-config \
        ${nasm_pkg} && \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${arch}" in \
        amd64) \
            rust_arch="x86_64-unknown-linux-gnu"; \
            rustup_sha256="6aeece6993e902708983b209d04c0d1dbb14ebb405ddb87def578d41f920f56d"; \
            ;; \
        arm64) \
            rust_arch="aarch64-unknown-linux-gnu"; \
            rustup_sha256="1cffbf51e63e634c746f741de50649bbbcbd9dbe1de363c9ecef64e278dba2b2"; \
            ;; \
        *) \
            echo "Unsupported target architecture: ${arch}" >&2; \
            exit 1; \
            ;; \
    esac; \
    curl --proto '=https' --tlsv1.2 -OsSf \
        "https://static.rust-lang.org/rustup/archive/1.27.1/${rust_arch}/rustup-init" && \
    echo "${rustup_sha256}  rustup-init" | sha256sum --check && \
    chmod +x rustup-init && \
    ./rustup-init -y --default-toolchain none --profile minimal && \
    rm -f rustup-init

ENV PATH="$PATH:/root/.cargo/bin"

COPY / /wprs
WORKDIR /wprs

RUN dpkg-buildpackage --sanitize-env -us -uc -b

WORKDIR /

RUN echo "Deb Files Created:" && ls *.deb
