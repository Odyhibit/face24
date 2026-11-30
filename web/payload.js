// Text representations of the raw codebook bytes carried by a Face24 QR.
export function payloadToHex(payload) {
  return Array.from(payload, byte => byte.toString(16).padStart(2, "0")).join("");
}

export function payloadToBase64(payload) {
  return btoa(String.fromCharCode(...payload));
}

export function parsePayload(text, format) {
  const value = text.replace(/\s/g, "");
  if (!value) throw new Error("Paste a hex or Base64 payload first.");
  let payload;
  if (format === "hex") {
    if (!/^(?:[0-9a-f]{2})+$/i.test(value))
      throw new Error("Hex must contain pairs of hexadecimal digits (0–9 and A–F). Whitespace is allowed.");
    payload = Uint8Array.from(value.match(/../g), pair => parseInt(pair, 16));
  } else if (format === "base64") {
    // Accept standard Base64, with or without its optional trailing padding.
    const unpadded = value.replace(/=+$/, "");
    if (!/^[A-Za-z0-9+/]+={0,2}$/.test(value) || unpadded.length % 4 === 1 ||
        (value.includes("=") && value.length % 4 !== 0))
      throw new Error("Enter valid standard Base64 using A–Z, a–z, 0–9, + and /.");
    payload = Uint8Array.from(atob(value), char => char.charCodeAt(0));
    if (payloadToBase64(payload).replace(/=+$/, "") !== unpadded)
      throw new Error("Base64 contains invalid trailing bits. Copy the complete payload again.");
  } else {
    throw new Error("Choose Hex or Base64.");
  }
  if (![64, 128, 256].includes(payload.length))
    throw new Error(`Payload has ${payload.length} bytes; expected 64, 128 or 256.`);
  return payload;
}
