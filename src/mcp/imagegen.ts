#!/usr/bin/env bun
// Stdio MCP server exposing image generation and editing through the router's native image routes.
// Codex hides its built-in image tool when its own login is a Free plan; this restores the tool for every
// model, and the router serves the request from an entitled account. Never logs prompts or image bytes.
import { mkdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, extname, join } from 'node:path';
import { isRecord } from '../json';

const MODEL = 'gpt-image-2';
const SIZES = ['auto', '1024x1024', '1536x1024', '1024x1536', '2048x2048', '2048x1152', '1152x2048', '3840x2160', '2160x3840'];
const QUALITIES = ['auto', 'low', 'medium', 'high'];
const MIME: Record<string, string> = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp' };

type Env = Record<string, string | undefined>;
type ToolResult = { content: ({ type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string })[]; isError?: boolean };
type Call = (path: string, body: string) => Promise<Response>;

const shared = {
  prompt: { type: 'string', description: 'What to draw (or, for edits, what to change). Quote any exact text.' },
  size: { type: 'string', enum: SIZES, description: 'Output size; default 1024x1024.' },
  quality: { type: 'string', enum: QUALITIES, description: 'low for drafts; high (default) for finals.' },
};
export const TOOLS = [
  { name: 'generate_image', description: 'Generate images from a text prompt with gpt-image-2. Saves PNGs locally and returns their paths and the images.',
    inputSchema: { type: 'object', properties: { ...shared, n: { type: 'integer', minimum: 1, maximum: 4, description: 'Number of variants; default 1.' } }, required: ['prompt'], additionalProperties: false } },
  { name: 'edit_image', description: 'Edit or combine existing local images with gpt-image-2 (inpainting, restyling, compositing). Saves PNGs locally and returns their paths and the images.',
    inputSchema: { type: 'object', properties: { ...shared, image_paths: { type: 'array', items: { type: 'string' }, minItems: 1, maxItems: 16, description: 'Absolute paths of the input images (png, jpg or webp).' } }, required: ['prompt', 'image_paths'], additionalProperties: false } },
];

function routerCall(env: Env): Call {
  const codexHome = env.CODEX_HOME || join(env.HOME || homedir(), '.codex');
  const base = (env.CODEX_ROUTER_URL || 'http://127.0.0.1:3468/v1').replace(/\/$/, '');
  return async (path, body) => {
    const auth: unknown = await Bun.file(join(codexHome, 'auth.json')).json();
    const tokens = isRecord(auth) && isRecord(auth.tokens) ? auth.tokens : {};
    if (typeof tokens.access_token !== 'string' || typeof tokens.account_id !== 'string') throw new Error('Codex is not signed in with ChatGPT');
    const headers: Record<string, string> = { authorization: `Bearer ${tokens.access_token}`, 'chatgpt-account-id': tokens.account_id, 'content-type': 'application/json' };
    return fetch(`${base}/${path}`, { method: 'POST', headers, body, signal: AbortSignal.timeout(600_000) });
  };
}

function option(args: Record<string, unknown>, name: string, choices: string[], fallback: string): string {
  const value = args[name];
  if (value === undefined) return fallback;
  if (typeof value !== 'string' || !choices.includes(value)) throw new Error(`${name} must be one of ${choices.join(', ')}`);
  return value;
}

async function save(response: Response, dir: string): Promise<ToolResult> {
  const text = await response.text();
  let parsed: unknown;
  try { parsed = JSON.parse(text); } catch { parsed = undefined; }
  if (!response.ok) {
    const error = isRecord(parsed) && isRecord(parsed.error) && typeof parsed.error.message === 'string' ? parsed.error.message
      : isRecord(parsed) && typeof parsed.detail === 'string' ? parsed.detail : text.slice(0, 300);
    return { content: [{ type: 'text', text: `Image request failed (HTTP ${response.status}): ${error}` }], isError: true };
  }
  const items = isRecord(parsed) && Array.isArray(parsed.data) ? parsed.data.filter(isRecord) : [];
  const images = items.map(item => item.b64_json).filter((value): value is string => typeof value === 'string');
  if (!images.length) return { content: [{ type: 'text', text: 'Image request returned no images.' }], isError: true };
  await mkdir(dir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const paths: string[] = [];
  for (const [index, data] of images.entries()) {
    const path = join(dir, `${stamp}-${index + 1}.png`);
    await Bun.write(path, Buffer.from(data, 'base64'));
    paths.push(path);
  }
  const revised = items.map(item => item.revised_prompt).find((value): value is string => typeof value === 'string');
  return { content: [{ type: 'text', text: `Saved:\n${paths.join('\n')}${revised ? `\nRevised prompt: ${revised}` : ''}` },
    ...images.map(data => ({ type: 'image' as const, data, mimeType: 'image/png' }))] };
}

export async function runTool(name: string, args: Record<string, unknown>, env: Env = process.env, call: Call = routerCall(env)): Promise<ToolResult> {
  const dir = join(env.CODEX_HOME || join(env.HOME || homedir(), '.codex'), 'generated_images', 'mcp');
  try {
    if (typeof args.prompt !== 'string' || !args.prompt.trim()) throw new Error('prompt is required');
    const size = option(args, 'size', SIZES, '1024x1024');
    const quality = option(args, 'quality', QUALITIES, 'high');
    if (name === 'generate_image') {
      const n = args.n ?? 1;
      if (typeof n !== 'number' || !Number.isInteger(n) || n < 1 || n > 4) throw new Error('n must be an integer from 1 to 4');
      return await save(await call('images/generations', JSON.stringify({ model: MODEL, prompt: args.prompt, size, quality, n })), dir);
    }
    if (name === 'edit_image') {
      const paths = args.image_paths;
      if (!Array.isArray(paths) || !paths.length || paths.some(path => typeof path !== 'string')) throw new Error('image_paths must list local image files');
      const images: { image_url: string }[] = [];
      for (const path of paths as string[]) {
        const type = MIME[extname(path).toLowerCase()];
        if (!type) throw new Error(`Unsupported image type: ${basename(path)}`);
        const file = Bun.file(path);
        if (!(await file.exists())) throw new Error(`No such file: ${path}`);
        images.push({ image_url: `data:${type};base64,${Buffer.from(await file.arrayBuffer()).toString('base64')}` });
      }
      // The ChatGPT image route refuses multipart uploads; it takes JSON with inline images.
      return await save(await call('images/edits', JSON.stringify({ model: MODEL, prompt: args.prompt, images, size, quality })), dir);
    }
    throw new Error(`Unknown tool: ${name}`);
  } catch (error) {
    return { content: [{ type: 'text', text: error instanceof Error ? error.message : String(error) }], isError: true };
  }
}

/** One JSON-RPC message in, at most one reply out (notifications get none). */
export async function handle(message: unknown, env: Env = process.env, call?: Call): Promise<Record<string, unknown> | undefined> {
  if (!isRecord(message) || typeof message.method !== 'string') return undefined;
  const { id, method } = message;
  if (id === undefined) return undefined;
  const reply = (result: unknown) => ({ jsonrpc: '2.0', id, result });
  if (method === 'initialize') {
    const params = isRecord(message.params) ? message.params : {};
    return reply({ protocolVersion: typeof params.protocolVersion === 'string' ? params.protocolVersion : '2025-06-18',
      capabilities: { tools: {} }, serverInfo: { name: 'imagegen', version: '1.0.0' } });
  }
  if (method === 'ping') return reply({});
  if (method === 'tools/list') return reply({ tools: TOOLS });
  if (method === 'tools/call') {
    const params = isRecord(message.params) ? message.params : {};
    const name = typeof params.name === 'string' ? params.name : '';
    return reply(await runTool(name, isRecord(params.arguments) ? params.arguments : {}, env, call));
  }
  return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
}

if (import.meta.main) {
  const decoder = new TextDecoder();
  let buffer = '';
  const write = (value: unknown) => process.stdout.write(`${JSON.stringify(value)}\n`);
  for await (const chunk of Bun.stdin.stream()) {
    buffer += decoder.decode(chunk, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (!line) continue;
      let message: unknown;
      try { message = JSON.parse(line); } catch { write({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }); continue; }
      // Calls run concurrently; each reply carries its own id.
      void handle(message).then(reply => { if (reply) write(reply); });
    }
  }
}
