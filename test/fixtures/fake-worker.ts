/**
 * Speaks the real worker protocol with the fake embedder, for CLI tests without a model.
 * A text containing CRASH-WORKER kills the process; FAIL-ITEM makes the request fail.
 */
import { decodeRequest, encodeVectors } from "../../src/embed-protocol";
import { fakeEmbed } from "./fake-embed";

const failText = process.env.OMPA_TEST_FAIL_TEXT ?? "FAIL-ITEM";
const send = (reply: unknown) => process.stdout.write(`${JSON.stringify(reply)}\n`);
send({ type: "ready", threads: 1 });
let buffer = "";
const decoder = new TextDecoder();
for await (const chunk of Bun.stdin.stream()) {
  buffer += decoder.decode(chunk, { stream: true });
  for (let n = buffer.indexOf("\n"); n >= 0; n = buffer.indexOf("\n")) {
    const request = decodeRequest(buffer.slice(0, n));
    buffer = buffer.slice(n + 1);
    if (request.texts.some(t => t.includes("CRASH-WORKER"))) process.exit(3);
    if (request.texts.some(t => t.includes(failText))) { send({ type: "error", id: request.id, error: "synthetic failure" }); continue; }
    const vectors = request.texts.map(t => fakeEmbed(request.kind, t));
    send({ type: "vectors", id: request.id, chunks: vectors.map(v => v.length / 384), data: encodeVectors(vectors) });
  }
}
process.exit(0);
