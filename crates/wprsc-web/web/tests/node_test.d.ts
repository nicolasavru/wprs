// Minimal ambient declarations for Node's built-in test runner and strict
// assertions so TypeScript unit tests compile with zero npm packages.

declare module "node:test" {
  export function test(
    name: string,
    fn: () => void | Promise<void>,
  ): void | Promise<void>;
}

declare module "node:assert/strict" {
  const assert: {
    equal<T>(actual: unknown, expected: T, message?: string): asserts actual is T;
    deepEqual<T>(actual: unknown, expected: T, message?: string): asserts actual is T;
    ok(value: unknown, message?: string): asserts value;
    match(value: string, regExp: RegExp, message?: string): void;
    throws(fn: () => unknown, error?: RegExp | Error, message?: string): void;
  };
  export default assert;
}

declare module "node:fs" {
  export function existsSync(path: string): boolean;
  export function readFileSync(path: string): Uint8Array;
}

declare module "node:path" {
  export function dirname(p: string): string;
  export function resolve(...paths: string[]): string;
}

declare module "node:url" {
  export function fileURLToPath(url: string): string;
}

declare module "node:zlib" {
  export function gzipSync(buf: Uint8Array, options?: { level?: number }): Uint8Array;
}

declare const process: {
  readonly env: Record<string, string | undefined>;
  cwd(): string;
};
