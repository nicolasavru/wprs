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

import type {
  AuthStatusResponse,
  DesktopStartResponse,
  LaunchResponse,
  LoginOkResponse,
  SessionStatusResponse,
  TargetsResponse,
} from "./types.js";

export type LoginResult =
  | { ok: true; data: LoginOkResponse }
  | { ok: false; status: number; error: string; retryAfterSecs?: number };

interface ErrorPayload {
  error?: string;
}

/**
 * Extracts a `#token=...` value from `window.location.hash` and immediately
 * strips it from the URL via `history.replaceState` so the bearer token does
 * not remain in the address bar or navigation history.
 */
export function extractAndStripHashToken(): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  const rawHash = window.location.hash;
  if (!rawHash || rawHash.length <= 1) {
    return null;
  }
  const params = new URLSearchParams(rawHash.slice(1));
  const token = params.get("token");
  if (!token) {
    return null;
  }
  params.delete("token");
  const remaining = params.toString();
  const cleanUrl =
    window.location.pathname +
    window.location.search +
    (remaining.length > 0 ? `#${remaining}` : "");
  window.history.replaceState(null, "", cleanUrl);
  return token;
}

async function parseErrorMessage(res: Response, fallback: string): Promise<string> {
  try {
    const body = (await res.json()) as ErrorPayload;
    if (typeof body.error === "string" && body.error.length > 0) {
      return body.error;
    }
  } catch {
    // Response body is not JSON.
  }
  return fallback;
}

export async function getAuthStatus(): Promise<AuthStatusResponse> {
  const res = await fetch("/api/auth/status", {
    method: "GET",
    credentials: "same-origin",
  });
  if (!res.ok) {
    throw new Error(
      await parseErrorMessage(res, `Auth status check failed (${res.status}).`),
    );
  }
  return (await res.json()) as AuthStatusResponse;
}

async function postLogin(payload: Record<string, string>): Promise<LoginResult> {
  const res = await fetch("/api/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    return { ok: true, data: (await res.json()) as LoginOkResponse };
  }
  const retryHeader = res.headers.get("Retry-After");
  const parsedRetry = retryHeader ? Number.parseInt(retryHeader, 10) : Number.NaN;
  const retryAfterSecs =
    Number.isFinite(parsedRetry) && parsedRetry > 0 ? parsedRetry : undefined;
  const fallback =
    res.status === 429
      ? "Too many login attempts. Please wait before retrying."
      : res.status === 401
        ? "Invalid credentials."
        : `Login failed (${res.status}).`;
  const error = await parseErrorMessage(res, fallback);
  return { ok: false, status: res.status, error, retryAfterSecs };
}

export function loginWithPam(
  username: string,
  password: string,
): Promise<LoginResult> {
  return postLogin({ username, password });
}

export function loginWithToken(token: string): Promise<LoginResult> {
  return postLogin({ token });
}

export async function logoutSession(): Promise<void> {
  await fetch("/api/logout", {
    method: "POST",
    credentials: "same-origin",
  });
}

export async function getSessionStatus(): Promise<SessionStatusResponse> {
  const res = await fetch("/api/session", {
    method: "GET",
    credentials: "same-origin",
  });
  if (!res.ok) {
    throw new Error(
      await parseErrorMessage(res, `Session query failed (${res.status}).`),
    );
  }
  return (await res.json()) as SessionStatusResponse;
}

export async function getTargets(): Promise<TargetsResponse> {
  const res = await fetch("/api/targets", {
    method: "GET",
    credentials: "same-origin",
  });
  if (!res.ok) {
    throw new Error(
      await parseErrorMessage(res, `Targets query failed (${res.status}).`),
    );
  }
  return (await res.json()) as TargetsResponse;
}

export async function startDesktop(de?: string): Promise<DesktopStartResponse> {
  const body = de ? { de } : {};
  const res = await fetch("/api/desktop/start", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(
      await parseErrorMessage(res, `Failed to start desktop (${res.status}).`),
    );
  }
  return (await res.json()) as DesktopStartResponse;
}

export async function launchApp(targetId: string): Promise<LaunchResponse> {
  const res = await fetch("/api/launch", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_id: targetId }),
  });
  if (!res.ok) {
    throw new Error(
      await parseErrorMessage(res, `Failed to launch app (${res.status}).`),
    );
  }
  return (await res.json()) as LaunchResponse;
}

/** Builds a same-origin `ws://` or `wss://` WebSocket URL for `path`. */
export function buildWebSocketUrl(path: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${path}`;
}
