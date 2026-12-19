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
