const assert = require('node:assert/strict');
const { spawn, execFileSync } = require('node:child_process');
const { once } = require('node:events');
const { mkdtempSync, rmSync, readFileSync, readlinkSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join, basename } = require('node:path');
const { chromium } = require('playwright-core');

async function run(test) {
    const config = mkdtempSync(join(tmpdir(), 'cpu-browser-'));
    const server = spawn(join(__dirname, '../cpu-inference'), ['--no-browser', '--port', '0'], {
        env: { ...process.env, XDG_CONFIG_HOME: config },
        stdio: ['ignore', 'pipe', 'inherit'],
    });
    let browser;
    try {
        const [message] = await Promise.race([
            once(server.stdout, 'data'),
            once(server, 'exit').then(() => {
                throw Error('Server stopped');
            }),
        ]);
        const url = message.toString().trim().split(' ').pop();
        browser = await chromium.launch({
            headless: process.env.HEADED !== '1',
            executablePath: process.env.CHROME || '/usr/bin/google-chrome',
        });
        await test(browser, url, server.pid);
    } finally {
        if (browser) await browser.close();
        server.kill('SIGINT');
        rmSync(config, { recursive: true, force: true });
    }
}

async function chat(browser, url) {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(url);
    assert.equal(await page.title(), 'CPU inference');
    for (const model of ['lfm', 'cpm', 'qwen']) {
        await page.selectOption('select', model);
        await page.waitForSelector('select:enabled');
        await page.fill('textarea', 'In one sentence, what is the capital of France?');
        await page.press('textarea', 'Enter');
        await page.waitForSelector('small');
        await page.waitForSelector('select:enabled', { timeout: 180000 });
        assert.equal(await page.textContent('#notice'), '');
        assert.match(await page.textContent('.answer'), /Paris/i);
        const stats = await page.textContent('small');
        assert.match(stats, /tok\/s .*TTFT .*Context .*RAM .*CPU .* tokens/);
        console.log(model, stats);
        if (model === 'lfm') {
            // Leave the worker idle, then capture the very first CPU reading.
            await page.waitForTimeout(1200);
            await page.evaluate(() => {
                const observer = new MutationObserver(() => {
                    const metrics = document.querySelectorAll('small');
                    if (metrics.length !== 2) return;
                    const match = metrics[1].textContent.match(/CPU (\d+)%/);
                    if (!match) return;
                    window.firstCPU = Number(match[1]);
                    observer.disconnect();
                });
                observer.observe(document.querySelector('#chat'), { childList: true, subtree: true });
            });
            await page.fill('textarea', 'Write a long story about this city.');
            await page.press('textarea', 'Enter');
            await page.waitForSelector('small:last-child:has-text("tok/s")');
            assert.ok((await page.evaluate(() => window.firstCPU)) > 0);
            await page.click('#send');
            await page.waitForSelector('select:enabled');
            assert.match(await page.locator('small').last().textContent(), /stopped/);
            await page.click('#fresh');
            assert.equal(await page.locator('.answer').count(), 0);
        }
    }
    await page.click('#unload');
    await page.waitForSelector('select:enabled');
    assert.equal(await page.locator('.answer').count(), 0);
    assert.equal(await page.inputValue('select'), '');
    assert.ok(await page.isDisabled('#send'));
    assert.ok(await page.isDisabled('#favorite'));
    assert.match(await page.textContent('#system'), /CPU \d+% · RAM [\d.]+ \/ [\d.]+ GiB/);
    assert.deepEqual(errors, []);
}

async function history(browser, url) {
    const page = await browser.newPage({ viewport: { width: 390, height: 780 } });
    await page.goto(url);
    await page.waitForSelector('select:enabled');
    const favorites = page.locator('option:not([hidden])');
    const count = await favorites.count();
    assert.ok(count > 0);
    assert.equal(await page.inputValue('select'), '');
    assert.ok(await page.isDisabled('#send'));
    await page.selectOption('select', 'lfm');
    await page.waitForSelector('select:enabled');
    await page.click('#favorite');
    await page.waitForSelector('#favorite[aria-pressed=false]:enabled');
    assert.equal(await favorites.count(), count - 1);
    await page.click('#favorite');
    await page.waitForSelector('#favorite[aria-pressed=true]:enabled');
    assert.equal(await favorites.count(), count);
    const ask = async (text, n) => {
        await page.fill('textarea', text);
        await page.press('textarea', 'Enter');
        await page.locator('small').nth(n).waitFor();
        await page.waitForSelector('select:enabled', { timeout: 90000 });
        assert.equal(await page.textContent('#notice'), '');
    };
    await ask('Remember my chosen city is Lisbon. Reply only OK.', 0);
    await page.reload();
    await page.waitForSelector('select:enabled');
    await page.click('#panel');
    await page.click('#threads button:first-child');
    await ask('Which city did I choose? Just its name.', 1);
    assert.match(await page.locator('.answer').last().textContent(), /Lisbon/i);
    await page.evaluate(() =>
        renderAnswer(document.querySelector('.answer'), '**bold** <img src=x>'),
    );
    assert.equal(await page.textContent('.answer strong'), 'bold');
    assert.equal(await page.locator('.answer img').count(), 0);
    await page.click('#panel');
    page.once('dialog', (d) => d.accept());
    await page.click('#threads button:last-child');
    await page.reload();
    await page.waitForSelector('select:enabled');
    assert.equal(await page.locator('#threads button').count(), 0);
}

// Measure the actual chat with sampling and Markdown rendering enabled.
async function throughput(browser, url) {
    const page = await browser.newPage();
    await page.goto(url);
    await page.selectOption('select', 'lfm');
    await page.waitForSelector('select:enabled');
    await page.fill('textarea', 'Explain how a rainbow forms and why the colors appear in order. Write 250 words.');
    await page.press('textarea', 'Enter');
    await page.waitForSelector('small');
    await page.waitForFunction(() => {
        const stats = document.querySelector('small').textContent;
        return Number(stats.match(/(\d+) tokens/)?.[1]) >= 128 || !document.querySelector('select').disabled;
    }, null, { timeout: 120000 });
    if (await page.isDisabled('select')) await page.click('#send');
    await page.waitForSelector('select:enabled');
    assert.equal(await page.textContent('#notice'), '');
    const stats = await page.textContent('small');
    console.log('LFM3', stats);
    assert.ok(Number(stats.match(/(\d+) tokens/)?.[1]) >= 128);
    assert.ok((await page.textContent('.answer')).trim());
}

// Same executable, prompt, context, seed, sampler and preparation on both paths.
async function parity(browser, url, pid, backend) {
    const page = await browser.newPage();
    await page.goto(url);
    const question = 'Explain how a rainbow forms and why the colors appear in order. Write 250 words.';
    const worker = join(__dirname, '../build/cpu-worker');
    const parse = (data) => {
        const records = data.toString().trim().split('\n').map((line) => JSON.parse(line));
        const last = records.at(-1);
        assert.ok(last.done && !last.error && last.tokens === 128, JSON.stringify(last));
        return { hex: records.map((r) => r.hex || '').join(''), rate: last.rate };
    };
    await page.selectOption('select', backend);
    await page.waitForSelector('select:enabled');
    const model = await page.locator('select').getAttribute('title');
    assert.equal(basename(model), backend === 'cpm' ? 'MiniCPM5-15B-A2.5B-Q6_K.gguf' : 'LFM3-1.7B-Q4_K_M.gguf');
    const response = page.waitForResponse(url + '/chat');
    await page.fill('textarea', question);
    await page.press('textarea', 'Enter');
    const web = parse(await (await response).body());
    await page.waitForSelector('select:enabled');
    const child = readFileSync('/proc/' + pid + '/task/' + pid + '/children', 'utf8').trim();
    assert.equal(readlinkSync('/proc/' + child + '/exe'), worker);
    const args = readFileSync('/proc/' + child + '/cmdline', 'utf8').split('\0').slice(1, -1);
    assert.deepEqual(args, [backend, model, '32000', '--prepare']);
    assert.ok((await page.textContent('small')).startsWith(web.rate.toFixed(2) + ' tok/s'));
    await page.click('#unload');
    await page.waitForSelector('select:enabled');
    const output = execFileSync(worker, args, {
        input: Buffer.byteLength(question) + '\n' + question,
        env: { ...process.env, OMP_PLACES: 'cores', OMP_PROC_BIND: 'close' },
        timeout: 120000,
    });
    const direct = parse(output);
    assert.equal(web.hex, direct.hex);
    console.log(model, '128 tokens identical, web', web.rate, 'direct', direct.rate);
}

async function main() {
    const scenario = process.argv[2];
    if (['parity', 'parity-cpm'].includes(scenario)) {
        process.env.CPU_CHAT_REPLAY = '1';
        process.env.MINI_CONTEXT = '32000';
        process.env.OMP_PLACES = 'cores';
        process.env.OMP_PROC_BIND = 'close';
        return run((browser, url, pid) => parity(browser, url, pid, scenario === 'parity' ? 'lfm' : 'cpm'));
    }
    if (scenario === 'throughput') return run(throughput);
    if (scenario && !['chat', 'history'].includes(scenario))
        throw Error('Usage: node tests/browser.cjs [chat|history|throughput|parity|parity-cpm]');
    if (scenario !== 'history') await run(chat);
    if (scenario !== 'chat') await run(history);
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
