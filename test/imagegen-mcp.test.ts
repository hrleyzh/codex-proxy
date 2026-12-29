import { expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { handle, runTool, TOOLS } from '../src/mcp/imagegen';

const PNG = Buffer.from('fixture-png').toString('base64');

test('lists generate and edit tools and answers the MCP handshake', async () => {
  const init = await handle({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } });
  expect(init).toMatchObject({ id: 1, result: { protocolVersion: '2025-06-18', capabilities: { tools: {} } } });
  expect(await handle({ jsonrpc: '2.0', method: 'notifications/initialized' })).toBeUndefined();
  const list = await handle({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  expect(list).toEqual({ jsonrpc: '2.0', id: 2, result: { tools: TOOLS } });
  expect(TOOLS.map(tool => tool.name)).toEqual(['generate_image', 'edit_image']);
  expect(await handle({ jsonrpc: '2.0', id: 3, method: 'resources/list' })).toMatchObject({ error: { code: -32601 } });
});

test('generates through the router, saves PNGs and returns paths and images', async () => {
  const home = await mkdtemp(tmpdir() + '/imagegen-');
  const sent: { path: string; body: unknown }[] = [];
  try {
    const result = await runTool('generate_image', { prompt: 'a doodle', n: 2, quality: 'low' }, { CODEX_HOME: home }, async (path, body) => {
      sent.push({ path, body: JSON.parse(String(body)) });
      return Response.json({ data: [{ b64_json: PNG }, { b64_json: PNG, revised_prompt: 'revised' }] });
    });
    expect(sent).toEqual([{ path: 'images/generations', body: { model: 'gpt-image-2', prompt: 'a doodle', size: '1024x1024', quality: 'low', n: 2 } }]);
    expect(result.isError).toBeUndefined();
    const text = result.content[0]!;
    expect(text.type).toBe('text');
    const paths = text.type === 'text' ? text.text.split('\n').filter(line => line.startsWith(home)) : [];
    expect(paths).toHaveLength(2);
    expect(await Bun.file(paths[0]!).text()).toBe('fixture-png');
    expect(result.content.slice(1)).toEqual([{ type: 'image', data: PNG, mimeType: 'image/png' }, { type: 'image', data: PNG, mimeType: 'image/png' }]);
  } finally { await rm(home, { recursive: true }); }
});

test('edits send local images as inline JSON and surface refusals as tool errors', async () => {
  const home = await mkdtemp(tmpdir() + '/imagegen-');
  try {
    await Bun.write(home + '/in.jpg', 'jpeg-bytes');
    let sent: unknown;
    const ok = await runTool('edit_image', { prompt: 'make it blue', image_paths: [home + '/in.jpg'] }, { CODEX_HOME: home }, async (path, body) => {
      expect(path).toBe('images/edits'); sent = JSON.parse(body); return Response.json({ data: [{ b64_json: PNG }] });
    });
    expect(ok.isError).toBeUndefined();
    expect(sent).toEqual({ model: 'gpt-image-2', prompt: 'make it blue', size: '1024x1024', quality: 'high',
      images: [{ image_url: `data:image/jpeg;base64,${Buffer.from('jpeg-bytes').toString('base64')}` }] });
    const refused = await runTool('generate_image', { prompt: 'x' }, { CODEX_HOME: home }, async () => Response.json({ detail: 'Forbidden' }, { status: 403 }));
    expect(refused).toEqual({ content: [{ type: 'text', text: 'Image request failed (HTTP 403): Forbidden' }], isError: true });
    const missing = await runTool('edit_image', { prompt: 'x', image_paths: [home + '/nope.png'] }, { CODEX_HOME: home }, async () => { throw new Error('unreachable'); });
    expect(missing.isError).toBe(true);
    expect((await runTool('generate_image', { prompt: 'x', size: '7x7' }, { CODEX_HOME: home })).isError).toBe(true);
  } finally { await rm(home, { recursive: true }); }
});
