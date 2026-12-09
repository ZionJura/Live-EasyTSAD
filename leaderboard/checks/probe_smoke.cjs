const { chromium, expect } = require("@playwright/test");
const { createHash } = require("node:crypto");
const { readFileSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");

const [target, directory, prefix] = process.argv.slice(2);
const benchmarkBytes = readFileSync(join(directory, "release-benchmark.json"));
const coreBytes = readFileSync(join(directory, "release-core-static-scores.json"));
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
const benchmark = JSON.parse(benchmarkBytes);
const core = JSON.parse(coreBytes);
const methodsByName = new Map(benchmark.methods.map((method) => [method.name, method]));
const methodCount = benchmark.methods.length;
const missingReferenceCount = Object.values(core.methods)
  .filter((evidence) => evidence.evidenceStatus === "missing_reference").length;

async function capture(page, label) {
  await page.screenshot({ path: join(directory, `${prefix}-${label}.png`) });
}

async function showFilters(page) {
  await page.getByRole("region", { name: "榜单筛选" }).evaluate((el) => {
    window.scrollTo(0, window.scrollY + el.getBoundingClientRect().top - 62);
  });
}

(async () => {
  expect(core.benchmarkSha256).toBe(digest(benchmarkBytes));
  expect(core.benchmarkRevision).toBe(benchmark.revision);
  const browser = await chromium.launch();
  const consoleErrors = [];
  const layout = {};
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: "zh-CN" });
    page.on("pageerror", (error) => consoleErrors.push(error.message));
    page.on("console", (message) => {
      if (["error", "warning"].includes(message.type())) consoleErrors.push(message.text());
    });
    page.on("requestfailed", (request) => {
      consoleErrors.push(`${request.failure()?.errorText} ${request.url()}`);
    });
    const benchmarkResponse = page.waitForResponse((res) => res.url().endsWith("/benchmark.json"));
    const coreResponse = page.waitForResponse((res) => res.url().endsWith("/core-static-scores.json"));
    await page.goto(target);
    for (const [response, expected] of [[benchmarkResponse, benchmarkBytes], [coreResponse, coreBytes]]) {
      const actual = await response;
      expect(actual.ok()).toBe(true);
      expect(digest(await actual.body())).toBe(digest(expected));
    }

    const ranking = page.locator(".ranking-table");
    const rows = ranking.locator("tbody tr");
    const scores = ranking.locator("td.static-cell");
    const probes = ranking.locator("td.probe-cell");
    const scroll = page.getByRole("region", { name: "结果表，可横向滚动" });
    const staticSort = page.getByRole("button", { name: "静态得分", exact: true });
    const probeSort = page.getByRole("button", { name: "探测核验得分", exact: true });
    await expect(rows).toHaveCount(methodCount);
    await expect(page.locator(".table-footer")).toContainText(`显示 ${methodCount} / ${methodCount} 个方法`);
    await expect(page.getByRole("navigation", { name: "榜单分页" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: /上一页|下一页/ })).toHaveCount(0);
    await expect(ranking.locator("th.verification-cell")).toHaveCount(2);
    await expect(ranking.getByRole("columnheader", { name: /正式|核心静态分/ })).toHaveCount(0);
    const visible = await rows.evaluateAll((elements) => elements.map((row) => ({
      name: row.querySelector(".method-name").textContent,
      staticText: row.querySelector("td.static-cell").textContent.trim(),
      probeText: row.querySelector("td.probe-cell").textContent.trim(),
    })));
    expect(new Set(visible.map((row) => row.name)).size).toBe(methodCount);
    const projection = ["method_id\tmethod_name\tcoreStaticScore\tevidenceStatus\tprobeVerificationScore\tformal_staticScore\tranking_static_display\tranking_probe_display"];
    for (const { name, staticText, probeText } of visible) {
      const method = methodsByName.get(name);
      const evidence = core.methods[method.id];
      expect(staticText).toBe(evidence.coreStaticScore.toFixed(2));
      expect(probeText).toBe(String(method.probeVerificationScore));
      projection.push([method.id, name, evidence.coreStaticScore, evidence.evidenceStatus,
        method.probeVerificationScore, method.staticScore ?? "", staticText, probeText].join("\t"));
    }
    expect(visible.filter((row) => row.staticText === "0.00")).toHaveLength(missingReferenceCount);
    expect(Object.values(core.methods).filter((evidence) => evidence.evidenceStatus === "missing_reference")).toHaveLength(missingReferenceCount);
    writeFileSync(join(directory, `${prefix}-field-projection.tsv`), projection.join("\n") + "\n");

    for (const [button, header, cells, values, format] of [
      [staticSort, "th.static-cell", scores, Object.values(core.methods).map((entry) => entry.coreStaticScore), (n) => n.toFixed(2)],
      [probeSort, "th.probe-cell", probes, benchmark.methods.map((method) => method.probeVerificationScore), String],
    ]) {
      await button.focus();
      for (const [key, direction, factor] of [["Enter", "descending", -1], ["Space", "ascending", 1]]) {
        await page.keyboard.press(key);
        await expect(ranking.locator(header)).toHaveAttribute("aria-sort", direction);
        await expect(cells).toHaveText([...values].sort((a, b) => factor * (a - b)).map(format));
      }
    }

    const matrixButton = page.getByRole("button", { name: "结果矩阵", exact: true });
    await matrixButton.click();
    const matrix = page.locator(".matrix-table");
    const mtsMethods = new Set(benchmark.results.filter((result) => result.schema === "mts").map((result) => result.method));
    await expect(matrix.locator("tbody tr")).toHaveCount(mtsMethods.size);
    await expect(matrix.locator(".verification-cell")).toHaveCount(0);
    await expect(matrix.getByRole("columnheader", { name: "均值", exact: true })).toHaveAttribute("aria-sort", "descending");
    await expect(matrix.getByRole("columnheader", { name: "PSM-ffill-v1", exact: true })).toBeVisible();
    await expect(matrix.locator("tbody tr").first().locator(".heat-cell")).toHaveCount(5);
    await matrix.getByRole("button", { name: "均值", exact: true }).click();
    await expect(matrix.getByRole("columnheader", { name: "均值", exact: true })).toHaveAttribute("aria-sort", "ascending");
    await showFilters(page);
    await capture(page, "matrix");
    await page.getByRole("button", { name: "排行榜", exact: true }).click();

    const metric = page.getByLabel("评测指标", { exact: true });
    await metric.selectOption("auprc");
    await expect(ranking.getByRole("button", { name: "AUPRC", exact: true })).toBeVisible();
    await metric.selectOption("event_f1");
    const datasetButton = page.getByRole("button", { name: "自定义数据集" });
    await datasetButton.focus();
    await page.keyboard.press("Enter");
    const pick = page.locator("#dataset-picker").getByRole("checkbox", { name: /^SMAP/ });
    await pick.focus();
    await page.keyboard.press("Space");
    await expect(pick).not.toBeChecked();
    await page.keyboard.press("Escape");
    await expect(datasetButton).toBeFocused();
    await page.getByRole("button", { name: "重置筛选", exact: true }).click();

    const method = benchmark.methods.find((entry) => entry.id === "CGAD");
    const search = page.getByLabel("搜索方法");
    const family = page.getByLabel("方法类型");
    await search.fill(method.name);
    await family.selectOption("传统方法");
    await expect(rows).toHaveCount(0);
    await family.selectOption(method.family);
    await expect(rows).toHaveCount(1);
    const open = rows.locator(".method-button");
    await open.focus();
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText(`正式 Verify 静态得分 ${method.staticScore}`);
    await expect(dialog).toContainText(`静态得分（核心实验分） ${core.methods[method.id].coreStaticScore.toFixed(2)}/100`);
    await expect(dialog).toContainText(`探测核验得分 ${method.probeVerificationScore}/100`);
    await expect(dialog.locator("tbody tr")).toHaveCount(5);
    await capture(page, "detail");
    await page.keyboard.press("Escape");
    await expect(open).toBeFocused();
    await family.selectOption("all");
    await search.fill("AutoEncoder");
    await expect(scores).toHaveText("0.00");
    await rows.locator(".method-button").click();
    await expect(dialog).toContainText("缺少可比参考，记实验性 0 分");
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "重置筛选", exact: true }).click();

    for (const [width, height] of [[1920, 1080], [1440, 1000], [1280, 900], [768, 940], [390, 844], [320, 740]]) {
      await page.setViewportSize({ width, height });
      await scroll.evaluate((el) => { el.scrollLeft = 0; });
      const measurements = await scroll.evaluate((el) => {
        const rect = (element) => element.getBoundingClientRect();
        const columns = [...el.querySelectorAll("th.verification-cell")].map((cell) => {
          const value = el.querySelector(`tbody td.${cell.classList[1]}`);
          const text = document.createRange();
          text.selectNodeContents(value);
          const textBox = text.getBoundingClientRect();
          const valueBox = rect(value);
          const style = getComputedStyle(value);
          return {
            width: rect(cell).width,
            centerOffset: Math.abs((textBox.left + textBox.right - valueBox.left - valueBox.right) / 2),
            whiteSpace: style.whiteSpace,
            numeric: style.fontVariantNumeric,
          };
        });
        return { columns, tableWidth: el.scrollWidth, regionWidth: el.clientWidth,
          documentWidth: document.documentElement.scrollWidth, viewport: document.documentElement.clientWidth };
      });
      layout[width] = measurements;
      expect(measurements.documentWidth).toBe(measurements.viewport);
      for (const col of measurements.columns) {
        expect(col.width).toBeGreaterThanOrEqual(54);
        expect(col.width).toBeLessThanOrEqual(74);
        expect(col.centerOffset).toBeLessThan(1);
        expect(col.whiteSpace).toBe("nowrap");
        expect(col.numeric).toContain("tabular-nums");
      }
      expect(Math.abs(measurements.columns[0].width - measurements.columns[1].width)).toBeLessThan(1);
      await showFilters(page);
      if (width === 1440) await capture(page, "desktop");
      if (width <= 390) {
        expect(measurements.tableWidth).toBeGreaterThan(measurements.regionWidth);
        const filterBounds = await page.locator(".filter-panel").evaluate((panel) => {
          const trigger = panel.querySelector(".dataset-trigger").getBoundingClientRect();
          const actions = panel.querySelector(".filter-right").getBoundingClientRect();
          return trigger.right <= actions.left || trigger.bottom <= actions.top;
        });
        expect(filterBounds).toBe(true);
        await expect(rows).toHaveCount(methodCount);
        await capture(page, `mobile-${width}`);
        await scroll.focus({ preventScroll: true });
        await page.keyboard.press("ArrowRight");
        await expect.poll(() => scroll.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
        await scores.first().scrollIntoViewIfNeeded();
        await expect(scores.first()).toBeInViewport();
        await probes.first().scrollIntoViewIfNeeded();
        await expect(probes.first()).toBeInViewport();
        await capture(page, `mobile-${width}-scores`);
      }
    }
    await page.getByLabel("检测任务").getByRole("button", { name: "单变量异常检测 UTS" }).click();
    const schema = page.getByLabel("训练方式");
    await schema.selectOption("zero_shot_cross_ds");
        await expect(rows).toHaveCount(methodCount);
    await search.fill("Adversarial_HMM_augmentation");
    await expect(rows).toHaveCount(1);
    await scroll.evaluate((el) => { el.scrollLeft = 0; });
    await showFilters(page);
    await capture(page, "mobile-long-name");
    await rows.locator(".method-button").click();
    await expect(dialog.getByRole("heading", { name: "Adversarial_HMM_augmentation" })).toBeVisible();
    expect(await dialog.evaluate((el) => el.scrollWidth === el.clientWidth)).toBe(true);
    await capture(page, "mobile-detail");
    await page.keyboard.press("Escape");
    await search.fill("");
    await matrixButton.click();
    await expect(matrix.locator("tbody tr")).toHaveCount(1);
    await expect(matrix.locator(".verification-cell")).toHaveCount(0);
    await scroll.focus({ preventScroll: true });
    await page.keyboard.press("End");
    await scroll.evaluate((el) => { el.scrollLeft = el.scrollWidth; });
    await expect(matrix.getByRole("columnheader", { name: "Yahoo", exact: true })).toBeInViewport();
    await showFilters(page);
    await capture(page, "mobile-matrix");
    expect(consoleErrors).toEqual([]);
    console.log(`${methodCount} score projections, ${missingReferenceCount} reference gaps, sorting, search, filters, matrix, details and keyboard passed.`);
    console.log(JSON.stringify(layout, null, 2));
    console.log(`Benchmark ${digest(benchmarkBytes)} · core ${digest(coreBytes)}`);
  } finally {
    writeFileSync(join(directory, `${prefix}-console.json`), JSON.stringify(consoleErrors, null, 2) + "\n");
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
