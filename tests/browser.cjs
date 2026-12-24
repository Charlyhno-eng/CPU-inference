const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { mkdtempSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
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
            executablePath: process.env.CHROME || '/usr/bin/google-chrome',
        });
        await test(browser, url);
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

async function main() {
    const scenario = process.argv[2];
    if (scenario && !['chat', 'history'].includes(scenario))
        throw Error('Usage: node tests/browser.cjs [chat|history]');
    if (scenario !== 'history') await run(chat);
    if (scenario !== 'chat') await run(history);
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
