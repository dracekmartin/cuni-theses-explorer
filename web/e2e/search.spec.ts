import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { catalogs } from "../src/texts";

// Two theses of TOPIC_THESES in explorer.testing.corpus, which the launcher of the API puts
// into test-db, and their pages in the fake DSpace of the launcher.
const solarThesis = {
  title: "Ukládání sluneční energie v rodinných domech",
  url: "https://dspace.fake.test/handle/fake-0001",
};
const imagesThesis = {
  title: "Neural networks for medical images",
  url: "https://dspace.fake.test/handle/fake-0003",
};

/** Fail with the list of violations when axe finds a failure of WCAG 2.1 A or AA in the page. */
async function expectAccessible(page: Page): Promise<void> {
  const report = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  expect(report.violations).toEqual([]);
}

test("a search lists the thesis that matches the query first", async ({ page }) => {
  await page.goto("/");
  // React renders after the load event, and axe would check an empty page.
  await expect(page.getByRole("searchbox")).toBeVisible();
  await expectAccessible(page);
  await page.getByRole("searchbox").fill("sluneční energie v bateriích");
  await page.getByRole("searchbox").press("Enter");

  const best = page.getByRole("link").first();
  await expect(best).toHaveText(solarThesis.title);
  await expect(best).toHaveAttribute("href", solarThesis.url);
  await expectAccessible(page);
});

test("after the switch of language, the page and the search are in English", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: catalogs.cs.switchLanguage }).click();
  await page.getByRole("searchbox", { name: catalogs.en.query }).fill("neural networks");
  const search = page.waitForRequest((request) => new URL(request.url()).pathname === "/v1/search");
  await page.getByRole("button", { name: catalogs.en.search }).click();

  expect(new URL((await search).url()).searchParams.get("lang")).toBe("en");
  await expect(page.getByRole("status")).toContainText(catalogs.en.thesesFound);
  const best = page.getByRole("link").first();
  await expect(best).toHaveText(imagesThesis.title);
  await expect(best).toHaveAttribute("href", imagesThesis.url);
  await expect(page.locator("html")).toHaveAttribute("lang", "en");
  await expect(page).toHaveTitle(catalogs.en.pageTitle);
  await expectAccessible(page);
});
