// Run with: node --experimental-default-type=module --test web/payload.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { payloadToHex, payloadToBase64, parsePayload } from "./payload.js";

const vectors = JSON.parse(readFileSync(new URL("./testvectors.json", import.meta.url), "utf8"));
for (const size of [64, 128, 256]) {
  test(`${size}-byte reference payloads survive hex and Base64 copy/paste`, () => {
    for (const base64 of vectors.models[size].payloads) {
      const bytes = Uint8Array.from(Buffer.from(base64, "base64"));
      const hex = payloadToHex(bytes);
      assert.equal(hex, Buffer.from(bytes).toString("hex"));
      assert.equal(payloadToBase64(bytes), base64);
      assert.deepEqual(parsePayload(hex.toUpperCase().match(/.{1,32}/g).join(" \n"), "hex"), bytes);
      assert.deepEqual(parsePayload(base64.match(/.{1,32}/g).join("\r\n"), "base64"), bytes);
      assert.deepEqual(parsePayload(base64.replace(/=+$/, ""), "base64"), bytes);
    }
  });
}

test("malformed encodings and unsupported payload sizes are rejected", () => {
  for (const text of ["", " \n", "abc", "gg".repeat(64), "0x" + "ab".repeat(64)])
    assert.throws(() => parsePayload(text, "hex"));
  const valid = payloadToBase64(new Uint8Array(64));
  for (const text of ["", "A", valid + "=", valid.slice(0, -2) + "-_", "AA=AA", valid.replace(/AA==$/, "AB==")])
    assert.throws(() => parsePayload(text, "base64"));
  for (const size of [1, 63, 65, 127, 129, 255, 257]) {
    const bytes = new Uint8Array(size);
    assert.throws(() => parsePayload(payloadToHex(bytes), "hex"), /expected 64, 128 or 256/);
    assert.throws(() => parsePayload(payloadToBase64(bytes), "base64"), /expected 64, 128 or 256/);
  }
});
