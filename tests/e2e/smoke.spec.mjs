import { test, expect } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

const ROUTES = [
  { hash: '#/dashboard', name: 'Dashboard' },
  { hash: '#/problems', name: 'Problems' },
  { hash: '#/curriculum', name: 'Curriculum' },
  { hash: '#/arena', name: 'Arena' },
  { hash: '#/labs', name: 'Labs' },
  { hash: '#/practice', name: 'Practice' },
];

for (const route of ROUTES) {
  test(`${route.name} renders cleanly with no JS errors or critical axe issues`, async ({ page }) => {
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto(`/${route.hash}`);
    await page.waitForSelector('nav[aria-label="Primary navigation"]', { timeout: 10_000 });
    await page.waitForTimeout(300);

    // No horizontal overflow
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    );
    expect(overflow, `${route.name} has horizontal overflow`).toBe(false);

    // No uncaught page JS errors
    expect(errors, `${route.name} threw JS errors: ${errors.join('; ')}`).toEqual([]);

    // Run axe accessibility audit (fail on critical violations)
    const results = await new AxeBuilder({ page }).analyze();
    const critical = results.violations.filter((v) => v.impact === 'critical');
    expect(
      critical,
      `${route.name} has critical axe violations: ${critical.map((c) => `${c.id}: ${c.help}`).join(', ')}`
    ).toEqual([]);
  });
}

test('Problem hash route survives reload', async ({ page }) => {
  await page.goto('/#/problems/gym-ridge-regression');
  await page.waitForSelector('text=Ridge Regression (Unpenalized Bias)', { timeout: 10_000 });
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Ridge Regression (Unpenalized Bias)' }).first()).toBeVisible();
});
