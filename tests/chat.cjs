// Optional integration test. Uses local GGUF weights and a real browser.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

async function run() {
    const server = spawn(join(__dirname, '../cpu-inference'), ['--port', '0', '--no-browser'], {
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
    } finally {
        if (browser) await browser.close();
        server.kill('SIGINT');
    }
}
run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
