import fs from "fs";
import http from "http";
import https from "https";
import { z } from "zod";
import GPT3Tokenizer from "gpt3-tokenizer";
import crypto from "crypto";
import secrets from "./secrets.json" with { type: "json" };
type Cookies = Record<string, string | undefined>;

function safeDecode(str: string): string {
  try {
    return decodeURIComponent(str);
  } catch {
    return str;
  }
}

function parseCookie(str: string): Cookies {
  const cookies: Cookies = {};
  for (const raw of str.split(';')) {
    const pair = raw.trim();
    const eqIdx = pair.indexOf('=');
    if (eqIdx < 1) continue;
    cookies[safeDecode(pair.slice(0, eqIdx))] = safeDecode(pair.slice(eqIdx + 1));
  }
  return cookies;
}

const REQUIRED_SECRETS = [
  "AUTH_KEY",
  "BEARER_TOKEN",
  "DEEPINFRA_BEARER_TOKEN",
  "OPENROUTER_BEARER_TOKEN",
  "TOGETHER_BEARER_TOKEN",
] as const;

const missingSecrets = REQUIRED_SECRETS.filter((key) => !secrets[key as keyof typeof secrets]);
if (missingSecrets.length > 0) {
  console.error(`FATAL: Missing keys in secrets.json:\n  ${missingSecrets.join("\n  ")}`);
  process.exit(1);
}

const MAX_TOKENS = 4097;
const TOKENS_SAFETY_MARGIN = 25;
// Room kept for the reply when older messages can be dropped to make it.
const MIN_COMPLETION_TOKENS = 500;
const tokenizer = new GPT3Tokenizer.default({ type: "gpt3" });

const origins = [
  process.env.FRONTEND_URL_1,
  process.env.FRONTEND_URL_2,
].flatMap((f) => (f ? [f] : []));

console.log("origins", origins);

const port = process.env.PORT ?? 3000;
const httpPort = process.env.HTTP_PORT ?? 8080;

const MODEL_SETTINGS = {
  "mistralai/Mixtral-8x7B-Instruct-v0.1": { provider: "deepinfra", authed: false },
  "meta-llama/Meta-Llama-3.1-405B-Instruct": { provider: "deepinfra", authed: false },
  "meta-llama/Llama-3-70b-chat-hf": { provider: "together", authed: false },
  "anthropic/claude-3-opus:beta": { provider: "openrouter", authed: false },
  "anthropic/claude-3.5-sonnet": { provider: "openrouter", authed: false },
  "mistralai/mistral-large": { provider: "openrouter", authed: false },
  "deepseek/deepseek-coder": { provider: "openrouter", authed: false },
  "gpt-3.5-turbo-instruct": { provider: "openai", authed: false },
  "gpt-3.5-turbo": { provider: "openai", authed: false },
  "gpt-4": { provider: "openai", authed: true },
  "gpt-4-1106-preview": { provider: "openai", authed: false },
  "gpt-4.1": { provider: "openai", authed: true },
  "gpt-4.1-mini": { provider: "openai", authed: true },
  "gpt-4.1-nano": { provider: "openai", authed: true },
  "gpt-5": { provider: "openai", authed: true },
  "gpt-5-chat-latest": { provider: "openai", authed: true },
  "gpt-4o-mini": { provider: "openai", authed: false },
  "gpt-4o": { provider: "openai", authed: false },
  "o1-preview": { provider: "openai", authed: true },
  "o1-mini": { provider: "openai", authed: true },
} as const;
type Model = keyof typeof MODEL_SETTINGS;
const MODELS = Object.keys(MODEL_SETTINGS) as Model[];

const NON_STREAMING_MODELS = new Set<Model>(["o1-preview", "o1-mini", "gpt-5"]);

interface Choice {
  text: string;
  index: number;
  finish_reason: string;
}

const MAX_MESSAGE_LENGTH = 4000;
const SLIDING_WINDOW_MESSAGES = 25;
// Hard cap on the raw request body. The sliding window keeps 25 messages of at
// most MAX_MESSAGE_LENGTH chars each, so 256KB leaves generous JSON headroom
// while preventing an unbounded body from buffering in memory.
const MAX_REQUEST_BODY_BYTES = 256 * 1024;

const MessageSchema = z.object({
  text: z.string(),
  party: z.enum(["bot", "human"]),
}).refine((m) => m.party !== "human" || m.text.length <= MAX_MESSAGE_LENGTH, {
  error: `human messages are limited to ${MAX_MESSAGE_LENGTH} characters`,
});
type Message = z.infer<typeof MessageSchema>;

const MessagesSchema = z.preprocess(
  (messages) =>
    Array.isArray(messages)
      ? messages.filter((m) =>
          (m?.party === "human" || m?.party === "bot") &&
          typeof m?.text === "string" &&
          !(m.party === "bot" && m.text.trim() === ""))
      : messages,
  z.array(MessageSchema)
);

const BodySchema = z.object({
  messages: MessagesSchema,
  model: z.enum(MODELS),
});

const CookiesSchema = z.object({
  "__Secure-authKey": z.string().optional(),
});

interface Data {
  id: string;
  object: string;
  created: number;
  choices: Choice[];
  model: string;
}

interface ChatData {
  id: string;
  object: string;
  created: number;
  model: string;
  choices?: ChatChoice[];
}

interface ChatChoice {
  delta: ChatDelta;
  index: number;
  finish_reason: string;
}

interface ChatDelta {
  content: string;
}

function chunkToDataArray<T = Data>(chunkString: string): T[] {
  const dataLines = chunkString.split("\n\n");
  const dataArray: T[] = [];
  for (let i = 0; i < dataLines.length; i++) {
    const dataLine = dataLines[i].trim();
    if (dataLine.startsWith("data: ")) {
      if (dataLine === "data: [DONE]") {
        return dataArray;
      }
      const dataString = dataLine.slice("data: ".length);
      const data = JSON.parse(dataString);
      if (data.error) {
        throw new HttpError(502, `Upstream error: ${data.error.message ?? JSON.stringify(data.error)}`);
      }
      dataArray.push(data);
    }
  }
  return dataArray;
}

function generatePrompt(messages: Message[]) {
  let prompt = `Hello, I am a chatbot powered by GPT-3. You can ask me anything and I will try my best to answer your questions.

To format my responses with code blocks, you can use the following markdown syntax:

\`\`\`
Your code goes here
\`\`\`

To format my responses with inline code, you can use the following markdown syntax:

\`Your code goes here\`

Feel free to ask me anything and I will do my best to help.

`;

  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    const { party, text } = message;
    if (party === "human") {
      prompt += `Human: ${text.trim()}\n\n`;
    } else if (party === "bot") {
      prompt += `Bot: ${text.trim()}\n\n`;
    }
  }
  // prompt for the bot
  prompt += "Bot: ";
  return prompt;
}


class DoubleNewlineReader {
  reader: ReadableStreamDefaultReader<Uint8Array<ArrayBuffer>>;
  buffer: string;
  decoder: InstanceType<typeof TextDecoder>;

  constructor(reader: ReadableStreamDefaultReader<Uint8Array<ArrayBuffer>>) {
    this.reader = reader;
    this.buffer = '';
    this.decoder = new TextDecoder();
  }

  async readUntilDoubleNewline() {
    while (true) {
      const pos = this.buffer.indexOf('\n\n');
      if (pos !== -1) {
        const upToDoubleNewline = this.buffer.substring(0, pos + 2);
        this.buffer = this.buffer.substring(pos + 2);
        return { done: false, value: upToDoubleNewline };
      }
      const { done, value } = await this.reader.read();
      if (done) {
        const remaining = (this.buffer + this.decoder.decode()).replace(/\r\n/g, "\n");
        this.buffer = '';
        return { done: remaining.length === 0, value: remaining };
      }
      const dataString = this.decoder.decode(value, { stream: true });
      this.buffer = (this.buffer + dataString).replace(/\r\n/g, "\n");
    }
  }
}

class HttpError extends Error {
  status: number;
  constructor(status: number, message: string, options?: ErrorOptions) {
    super(message, options);
    this.status = status;
  }
}

async function upstreamHttpError(response: Response): Promise<HttpError> {
  const text = await response.text();
  const isHtml = response.headers.get("content-type")?.includes("text/html");
  let detail = isHtml ? response.statusText : text;
  try {
    detail = JSON.parse(text).error?.message ?? text;
  } catch {}
  return new HttpError(502, `Upstream error (HTTP ${response.status})${detail ? `: ${detail}` : ""}`);
}

function timeSafeCompare(a: string, b: string) {
  // Brad Hill's Double HMAC pattern
  const key = crypto.randomBytes(32);
  const ah = crypto.createHmac('sha256', key).update(a).digest();
  const bh = crypto.createHmac('sha256', key).update(b).digest();
  return crypto.timingSafeEqual(ah, bh) && a === b;
}

const UPSTREAM_MAX_ATTEMPTS = 3;
const UPSTREAM_RETRY_BASE_DELAY_MS = 300;
const UPSTREAM_RETRY_MAX_DELAY_MS = 5000;

function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason ?? new Error("Aborted"));
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason ?? new Error("Aborted"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function fetchUpstreamWithRetry(apiUrl: string, options: RequestInit, signal: AbortSignal): Promise<Response> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= UPSTREAM_MAX_ATTEMPTS; attempt++) {
    const lastAttempt = attempt === UPSTREAM_MAX_ATTEMPTS;
    try {
      const response = await fetch(apiUrl, options);
      if ((response.status >= 500 || response.status === 429 || response.status === 408) && !lastAttempt) {
        console.warn(`upstream returned ${response.status}, retrying (attempt ${attempt}/${UPSTREAM_MAX_ATTEMPTS})`);
        await response.body?.cancel();
        const retryAfterMs = Number(response.headers.get("retry-after")) * 1000;
        const backoffMs = UPSTREAM_RETRY_BASE_DELAY_MS * 2 ** (attempt - 1);
        await abortableDelay(Math.min(Math.max(retryAfterMs || 0, backoffMs), UPSTREAM_RETRY_MAX_DELAY_MS), signal);
        continue;
      }
      return response;
    } catch (error) {
      if (signal.aborted) throw error;
      lastError = error;
      if (lastAttempt) throw new HttpError(502, "Upstream error: no response from the model provider", { cause: error });
      console.warn(`upstream fetch failed, retrying (attempt ${attempt}/${UPSTREAM_MAX_ATTEMPTS}):`, (error as Error).message);
      await abortableDelay(UPSTREAM_RETRY_BASE_DELAY_MS * 2 ** (attempt - 1), signal);
    }
  }
  throw lastError;
}

interface ModelConfig {
  apiType: 'chat' | 'instruct'
  systemMessage: 'default' | 'custom'
  bearerToken: string | undefined
  apiUrl: string
  stop: string | undefined
  streaming: boolean
  authed: boolean
}

function getModelConfig(model: Model): ModelConfig {
  const { provider, authed } = MODEL_SETTINGS[model];
  switch (provider) {
    case "deepinfra":
      return {
        apiType: 'chat',
        systemMessage: 'default',
        bearerToken: secrets.DEEPINFRA_BEARER_TOKEN,
        apiUrl: "https://api.deepinfra.com/v1/openai/chat/completions",
        stop: "END_OF_STREAM",
        streaming: true,
        authed,
      }
    case "together":
      return {
        apiType: 'chat',
        systemMessage: 'default',
        bearerToken: secrets.TOGETHER_BEARER_TOKEN,
        apiUrl: "https://api.together.xyz/v1/chat/completions",
        stop: "<|eot_id|>",
        streaming: true,
        authed,
      }
    case "openrouter":
      return {
        apiType: 'chat',
        systemMessage: 'default',
        bearerToken: secrets.OPENROUTER_BEARER_TOKEN,
        apiUrl: "https://openrouter.ai/api/v1/chat/completions",
        stop: "END_OF_STREAM",
        streaming: true,
        authed,
      }
    case "openai": {
      const streaming = !NON_STREAMING_MODELS.has(model);
      return {
        apiType: model === "gpt-3.5-turbo-instruct" ? 'instruct' : 'chat',
        systemMessage: model === "o1-preview" || model === "o1-mini" ? 'default' : 'custom',
        bearerToken: secrets.BEARER_TOKEN,
        apiUrl: model === "gpt-3.5-turbo-instruct" ? "https://api.openai.com/v1/completions" : "https://api.openai.com/v1/chat/completions",
        stop: streaming ? "END_OF_STREAM" : undefined,
        streaming,
        authed,
      }
    }
  }
}

async function streamChatCompletion(onChunk: (content: string) => void, authKey: string | undefined, messages: Message[], model: Model, modelConfig: ModelConfig, signal: AbortSignal) {
  const { systemMessage, bearerToken, stop, apiUrl, streaming, authed } = modelConfig;

  if (authed && !timeSafeCompare(authKey ?? "", secrets.AUTH_KEY ?? "")) {
    throw new HttpError(403, "Invalid auth key");
  }
  const chatMessages = [
    ...(systemMessage === 'custom' ? [{
      role: "system",
      content: "You are a helpful AI language model assistant.",
    }] : []),
    ...messages.map((m) => ({
      role: m.party === "human" ? "user" : "assistant",
      content: m.text,
    })),
  ];
  const options = {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${bearerToken}`,
    },
    body: JSON.stringify({
      model,
      messages: chatMessages,
      stream: streaming,
      stop,
    }),
    signal,
  };
  const response = await fetchUpstreamWithRetry(apiUrl, options, signal);
  if (!response.ok) {
    throw await upstreamHttpError(response);
  }
  if (!response.body) {
    throw new Error("No response body");
  }

  if (!streaming) {
    const result = await response.text()
    const data = JSON.parse(result)
    const message = data.choices?.[0]?.message
    const completion = message?.content ?? message?.refusal
    if (typeof completion !== "string") {
      throw new HttpError(502, "Upstream error: no completion in response");
    }
    onChunk(completion);
    console.log("completion", completion);
    return
  }

  const reader = response.body.getReader();
  try {
    const doubleNewlineReader = new DoubleNewlineReader(reader);
    let completion = "";
    while (true) {
      const { done, value: dataString } = await doubleNewlineReader.readUntilDoubleNewline();
      if (done) {
        break;
      }
      const dataArray = chunkToDataArray<ChatData>(dataString);

      for (let i = 0; i < dataArray.length; i++) {
        const data = dataArray[i];
        const { choices } = data;
        if (!choices?.length) {
          continue
        }
        const lastChoice = choices[choices.length - 1];
        const { delta } = lastChoice;
        const content = delta.content ?? "";
        if (content) onChunk(content);
        completion += content;
      }
    }
    console.log("completion", completion);
  } finally {
    await reader.cancel();
  }
}

async function streamInstructCompletion(onChunk: (content: string) => void, messages: Message[], model: Model, modelConfig: ModelConfig, signal: AbortSignal) {
  const { bearerToken, apiUrl } = modelConfig;

  const countTokens = (text: string) => tokenizer.encode(text).bpe.length;
  let prompt = generatePrompt(messages);
  let promptTokens = countTokens(prompt);

  // Drop the oldest messages until the reply has room, keeping a human message.
  // Per-message counts pick how many, to avoid re-encoding the prompt per drop.
  const budget = MAX_TOKENS - TOKENS_SAFETY_MARGIN - MIN_COMPLETION_TOKENS;
  if (promptTokens > budget) {
    const emptyPromptTokens = countTokens(generatePrompt([]));
    const messageTokens = messages.map((m) => countTokens(generatePrompt([m])) - emptyPromptTokens);
    let start = 0;
    let estimate = promptTokens;
    while (promptTokens > budget && messages.slice(start + 1).some((m) => m.party === "human")) {
      do {
        estimate -= messageTokens[start];
        start++;
      } while (messages[start].party === "bot");
      if (estimate > budget && messages.slice(start + 1).some((m) => m.party === "human")) continue;
      prompt = generatePrompt(messages.slice(start));
      promptTokens = countTokens(prompt);
      estimate = promptTokens;
    }
  }

  if (promptTokens >= MAX_TOKENS - TOKENS_SAFETY_MARGIN) {
    throw new HttpError(400, "Too many tokens.");
  }

  const temperature = 0.5;
  const options = {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${bearerToken}`,
    },
    body: JSON.stringify({
      model,
      prompt,
      temperature,
      max_tokens: MAX_TOKENS - promptTokens - TOKENS_SAFETY_MARGIN,
      stream: true,
      stop: ["END_OF_STREAM", "\nHuman:"],
    }),
    signal,
  };
  const response = await fetchUpstreamWithRetry(apiUrl, options, signal);

  if (!response.ok) {
    throw await upstreamHttpError(response);
  }
  if (!response.body) {
    throw new Error("No response body");
  }

  const reader = response.body.getReader();
  try {
    const doubleNewlineReader = new DoubleNewlineReader(reader);
    let completion = "";
    while (true) {
      const { done, value: dataString } = await doubleNewlineReader.readUntilDoubleNewline();
      if (done) {
        break;
      }

      // Convert the binary data to a string
      const dataArray = chunkToDataArray(dataString);

      for (let i = 0; i < dataArray.length; i++) {
        const data = dataArray[i];
        const token = data.choices[0].text;
        if (token) onChunk(token);
        completion += token;
      }
    }
    console.log("completion", completion.trim());
  } finally {
    await reader.cancel();
  }
}

async function postGenerateChatCompletionStreaming(reqCookies: Cookies, res: http.ServerResponse, reqBody: string) {
  const ac = new AbortController();
  res.on("close", () => ac.abort());
  try {
    const cookies = CookiesSchema.parse(reqCookies);
    let parsed: unknown;
    try {
      parsed = JSON.parse(reqBody);
    } catch (error) {
      throw new HttpError(400, (error as Error).message);
    }
    const body = BodySchema.parse(parsed);
    const authKey = cookies["__Secure-authKey"];
    const model = body.model;
    const messages = body.messages.slice(-SLIDING_WINDOW_MESSAGES);
    while (messages[0]?.party === "bot") messages.shift();
    const lastHumanMessage = messages.findLast((m) => m.party === "human");

    if (!lastHumanMessage) {
      throw new HttpError(400, "Validation error: no human message found");
    }

    console.log("model", model);
    console.log("human-prompt", lastHumanMessage.text);

    const modelConfig = getModelConfig(model);

    res.setHeader("Transfer-Encoding", "chunked");
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");

    const onChunk = (content: string) => res.write(content);
    const { apiType } = modelConfig;
    if (apiType === 'chat') {
      await streamChatCompletion(onChunk, authKey, messages, model, modelConfig, ac.signal);
    } else if (apiType === 'instruct') {
      await streamInstructCompletion(onChunk, messages, model, modelConfig, ac.signal);
    }
    res.end();
  } catch (error) {
    if (ac.signal.aborted) return;
    console.error("error", error);
    try {
      if (!res.headersSent) {
        const message = error instanceof z.ZodError ? z.prettifyError(error) : (error as Error).message;
        const errorBody = JSON.stringify({
          success: false,
          error: { message },
        });
        res.statusCode =
          error instanceof HttpError ? error.status :
          error instanceof z.ZodError ? 400 :
          502;
        res.removeHeader("Transfer-Encoding");
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Content-Length", Buffer.byteLength(errorBody));
        res.write(errorBody);
      } else if (!res.writableEnded) {
        res.destroy();
      }
    } catch (e) {
      console.error("e", e);
      // do nothing
    } finally {
      if (!res.writableEnded && !res.destroyed) {
        res.end();
      }
    }
  }
};

function postIsAuthed(reqCookies: Cookies, res: http.ServerResponse) {
  try {
    const cookies = CookiesSchema.parse(reqCookies);
    const authKey = cookies["__Secure-authKey"];
    res.write(JSON.stringify({
      success: true,
      isAuthed: timeSafeCompare(authKey ?? "", secrets.AUTH_KEY ?? ""),
    }));
  } catch (error) {
    console.error("error", error);
    try {
      res.setHeader("Content-Type", "application/json");
      res.write(JSON.stringify({
        success: false,
        error: { message: (error as Error).message },
      }));
    } catch (e) {
      console.error("e", e);
      // do nothing
    }
  } finally {
    res.end();
  }
}

const setCors = (req: http.IncomingMessage, res: http.ServerResponse) => {
  if (origins.includes(req.headers.origin ?? "")) {
    res.setHeader("Access-Control-Allow-Methods", "POST");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type");
    res.setHeader("Access-Control-Max-Age", "86400");
    res.setHeader("Access-Control-Allow-Origin", req.headers.origin ?? "");
    res.setHeader("Access-Control-Allow-Credentials", "true");
  }
};

const requestListener = (req: http.IncomingMessage, res: http.ServerResponse) => {
  if (req.url === "/robots.txt") {
    res.writeHead(200, { "Content-Type": "text/plain" });
    res.end("User-agent: *\nDisallow: /\n");
  }
  else if (req.url === "/") {
    res.writeHead(200, { "Content-Type": "text/plain" });
    res.write("OK");
    res.end();
  }
  else if (req.method === "OPTIONS" && req.url === "/is-authed") {
    setCors(req, res);
    res.end();
  }
  else if (req.method === "OPTIONS" && req.url === "/generate-chat-completion-streaming") {
    setCors(req, res);
    res.end();
  }
  else if (req.method === "POST" && req.url === "/is-authed") {
    setCors(req, res);
    res.setHeader("Content-Type", "application/json");
    const reqCookies = req.headers.cookie ? parseCookie(req.headers.cookie) : {};
    req.on("data", () => {});
    req.on("end", () => {
      postIsAuthed(reqCookies, res);
    });
  }
  else if (req.method === "POST" && req.url === "/generate-chat-completion-streaming") {
    setCors(req, res);
    const reqCookies = req.headers.cookie ? parseCookie(req.headers.cookie) : {};
    const reqBody: Buffer[] = [];
    let bodyBytes = 0;
    let rejected = false;
    req.on("data", (chunk: Buffer) => {
      if (rejected) return;
      bodyBytes += chunk.length;
      if (bodyBytes > MAX_REQUEST_BODY_BYTES) {
        rejected = true;
        res.writeHead(413, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ success: false, error: { message: "Request body too large" } }));
        req.destroy();
        return;
      }
      reqBody.push(chunk);
    });
    req.on("end", async () => {
      if (rejected) return;
      await postGenerateChatCompletionStreaming(reqCookies, res, Buffer.concat(reqBody).toString());
    });
  }
  else if (req.url === "/is-authed" || req.url === "/generate-chat-completion-streaming") {
    setCors(req, res);
    res.writeHead(405, { "Content-Type": "text/plain", Allow: "POST, OPTIONS" });
    res.end("Method not allowed");
  }
  else {
    res.writeHead(404, { "Content-Type": "text/plain" });
    res.end("Not found");
  }
}

const httpsServer = https
  .createServer(
    {
      key: fs.readFileSync("./key.pem"),
      cert: fs.readFileSync("./cert.pem"),
    },
    requestListener
  )
  .listen(port, () => {
    console.log(`Server running on port ${port}`);
  });

const httpServer = http.createServer((_req, res) => {
  res.writeHead(403, { "Content-Type": "text/plain" });
  res.end("Forbidden");
}).listen(httpPort);

for (const server of [httpsServer, httpServer]) {
  server.on("error", (error) => {
    console.error(`FATAL: ${error.message}`);
    process.exit(1);
  });
}

process.on('SIGTERM', () => {
  console.log('SIGTERM received, closing servers');
  httpsServer.close();
  httpServer.close();
});

process.on('SIGINT', () => {
  console.log('\nSIGINT received, closing servers');
  httpsServer.close();
  httpServer.close();
});
