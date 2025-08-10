import http from "http";
import { WebSocketServer } from "ws";
import {
  BedrockRuntimeClient,
  InvokeModelWithBidirectionalStreamCommand,
} from "@aws-sdk/client-bedrock-runtime";
import { NodeHttp2Handler } from "@smithy/node-http-handler";

/** ===== Config ===== */
const PORT = parseInt(process.env.PORT || "8080", 10);
const MODEL_ID = process.env.BEDROCK_MODEL_ID || "amazon.nova-sonic-v1:0";
const BEDROCK_REGION = process.env.BEDROCK_REGION || "ap-northeast-1";

/** ===== Small async queue to feed Bedrock stream in realtime ===== */
function makeStream() {
  const END = Symbol("end");
  const q = [];
  let resolver = null;
  const push = (item) => {
    if (resolver) { const r = resolver; resolver = null; r(item); }
    else q.push(item);
  };
  const end = () => push(END);
  const nextItem = () =>
    q.length ? Promise.resolve(q.shift()) : new Promise((res) => (resolver = res));
  async function* iterable() {
    while (true) {
      const item = await nextItem();
      if (item === END) break;
      yield item;
    }
  }
  return { iterable, push, end };
}

const enc = new TextEncoder();
const dec = new TextDecoder();
const toChunk = (obj) => ({ chunk: { bytes: enc.encode(JSON.stringify(obj)) } });

function log(...a) { console.log(new Date().toISOString(), ...a); }

/** ===== Per-connection session ===== */
class SonicSession {
  constructor(ws) {
    this.ws = ws;
    this.turn = 1;
    this.started = false;
    this.closed = false;
    this.cfg = {
      voiceId: "amy",
      sampleRateHz: 16000,
      temperature: 0.7,
      topP: 0.9,
      maxTokens: 1024,
      system: "",
    };
    this.bedrock = new BedrockRuntimeClient({
      region: BEDROCK_REGION,
      requestHandler: new NodeHttp2Handler({ maxConcurrentStreams: 8 }),
    });
    this.stream = makeStream(); // { iterable, push, end }
  }

  async onClient(msg) {
    if (this.closed) return;
    switch (msg?.type) {
      case "start":
        if (this.started) return;
        if (msg.session) this.cfg = { ...this.cfg, ...msg.session };
        await this.openBedrock();
        await this.startPrompt();
        this.started = true;
        break;

      case "audio":
        if (!this.started) return;
        this.stream.push(toChunk({
          event: { audioInput: { promptName: `turn-${this.turn}`, contentName: "mic-1", content: msg.base64 } }
        }));
        break;

      case "endTurn":
        if (!this.started) return;
        this.stream.push(toChunk({ event: { contentEnd: { promptName: `turn-${this.turn}`, contentName: "mic-1" } } }));
        this.stream.push(toChunk({ event: { promptEnd: { promptName: `turn-${this.turn}` } } }));
        this.turn++;
        await this.startPrompt();
        break;

      case "endSession":
        await this.close();
        break;

      default:
        // ignore
        break;
    }
  }

  async openBedrock() {
    const body = this.stream.iterable(); // async generator fed by push()
    const cmd = new InvokeModelWithBidirectionalStreamCommand({ modelId: MODEL_ID, body });
    log("[bridge] opening bedrock stream", MODEL_ID, BEDROCK_REGION);
    const res = await this.bedrock.send(cmd);

    // Prime the session (inference config)
    this.stream.push(toChunk({
      event: { sessionStart: { inferenceConfiguration: {
        maxTokens: this.cfg.maxTokens, topP: this.cfg.topP, temperature: this.cfg.temperature
      } } }
    }));

    // Read model events → forward to browser
    (async () => {
      try {
        for await (const part of res.body) {
          const txt = dec.decode(part?.chunk?.bytes ?? new Uint8Array());
          if (!txt) continue;
          let ev; try { ev = JSON.parse(txt); } catch { continue; }

          if (ev.event?.textOutput) {
            const { role, content } = ev.event.textOutput;
            this.send({ type: role === "USER" ? "asr" : "assistant_text", text: content });
          }
          if (ev.event?.audioOutput) {
            this.send({ type: "tts", base64: ev.event.audioOutput.content });
          }
          if (ev.event?.usageEvent) {
            this.send({ type: "usage", ...ev.event.usageEvent });
          }
          if (ev.event?.completionEnd) {
            this.send({ type: "done", stopReason: ev.event.completionEnd.stopReason });
          }
        }
        log("[bridge] bedrock stream ended");
      } catch (e) {
        log("[bridge] bedrock error", e?.name, e?.message);
        this.send({ type: "error", error: String(e?.name || "BedrockError"), detail: e?.message });
      } finally {
        this.closed = true;
        try { this.ws.close(); } catch {}
      }
    })().catch(() => {});
  }

  async startPrompt() {
    const p = `turn-${this.turn}`;
    // promptStart (sets output configs inc. TTS)
    this.stream.push(toChunk({
      event: {
        promptStart: {
          promptName: p,
          textOutputConfiguration: { mediaType: "text/plain" },
          audioOutputConfiguration: {
            mediaType: "audio/lpcm",
            sampleRateHertz: this.cfg.sampleRateHz,
            sampleSizeBits: 16,
            channelCount: 1,
            encoding: "base64",
            audioType: "SPEECH",
            voiceId: this.cfg.voiceId,
          },
          toolUseOutputConfiguration: { mediaType: "application/json" },
        },
      },
    }));

    // optional system on first turn
    if (this.turn === 1 && this.cfg.system) {
      this.stream.push(toChunk({
        event: {
          contentStart: {
            promptName: p, contentName: "sys-1", type: "TEXT", interactive: false, role: "SYSTEM",
            textInputConfiguration: { mediaType: "text/plain" },
          }
        }
      }));
      this.stream.push(toChunk({ event: { textInput: { promptName: p, contentName: "sys-1", content: this.cfg.system } } }));
      this.stream.push(toChunk({ event: { contentEnd: { promptName: p, contentName: "sys-1" } } }));
    }

    // open mic content
    this.stream.push(toChunk({
      event: {
        contentStart: {
          promptName: p, contentName: "mic-1", type: "AUDIO", interactive: true, role: "USER",
          audioInputConfiguration: {
            mediaType: "audio/lpcm",
            sampleRateHertz: this.cfg.sampleRateHz,
            sampleSizeBits: 16,
            channelCount: 1,
            audioType: "SPEECH",
            encoding: "base64",
          },
        },
      },
    }));
  }

  send(obj) {
    if (this.ws.readyState === this.ws.OPEN) {
      try { this.ws.send(JSON.stringify(obj)); } catch {}
    }
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    try { this.stream.end(); } catch {}
    try { this.ws.close(); } catch {}
  }
}

/** ===== HTTP + WS ===== */
const httpServer = http.createServer((_req, res) => {
  res.writeHead(200, { "content-type": "text/plain" });
  res.end("ok\n");
});

const wss = new WebSocketServer({ server: httpServer });
wss.on("connection", (ws) => {
  log("[ws] client connected");
  const session = new SonicSession(ws);

  ws.on("message", async (buf) => {
    let msg = null;
    try { msg = JSON.parse(buf.toString()); }
    catch { log("[ws] bad json"); return; }
    await session.onClient(msg);
  });

  ws.on("close", () => { log("[ws] closed"); session.close().catch(() => {}); });
  ws.on("error", (e) => { log("[ws] error", e?.message); session.close().catch(() => {}); });
});

setInterval(() => {
  for (const ws of wss.clients) {
    if (ws.readyState === ws.OPEN) { try { ws.ping(); } catch {} }
  }
}, 30000);

httpServer.listen(PORT, () => log(`server listening on :${PORT}`));
