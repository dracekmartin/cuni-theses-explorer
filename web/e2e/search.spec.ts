import { expect, test, type Page } from "@playwright/test";
import { buildSearchResponse, buildThesisHit } from "../src/testing/theses";
import { catalogs } from "../src/texts";

/** Answer every search with the theses of `ids` in that order, and return a list of URLs. */
async function fakeSearch(page: Page, ids: string[]): Promise<URL[]> {
  const searches: URL[] = [];
  const found = buildSearchResponse(ids.map((id) => buildThesisHit(id)));
  await page.route(
    (url) => url.pathname === "/v1/search",
    (route) => {
      searches.push(new URL(route.request().url()));
      return route.fulfill({ json: found });
    },
  );
  return searches;
}

test("a search lists the theses that the API found", async ({ page }) => {
  const searches = await fakeSearch(page, ["fake-thesis-2", "fake-thesis-1"]);

  await page.goto("/");
  await page.getByRole("searchbox").fill("fake query");
  await page.getByRole("searchbox").press("Enter");

  await expect(page.getByRole("link")).toHaveText(
    ["fake-thesis-2", "fake-thesis-1"].map((id) => buildThesisHit(id).title),
  );
  await expect(page.getByRole("link").first()).toHaveAttribute(
    "href",
    buildThesisHit("fake-thesis-2").dspace_url,
  );
  expect(searches.map((url) => url.searchParams.get("q"))).toEqual(["fake query"]);
});

test("after the switch of language, the page and the search are in English", async ({ page }) => {
  const searches = await fakeSearch(page, ["fake-thesis-1"]);

  await page.goto("/");
  await page.getByRole("button", { name: catalogs.cs.switchLanguage }).click();
  await page.getByRole("searchbox", { name: catalogs.en.query }).fill("fake query");
  await page.getByRole("button", { name: catalogs.en.search }).click();

  await expect(page.getByRole("link")).toHaveText([buildThesisHit("fake-thesis-1").title]);
  await expect(page.getByText(`, ${catalogs.en.defended}`)).toBeVisible();
  await expect(page.locator("html")).toHaveAttribute("lang", "en");
  await expect(page).toHaveTitle(catalogs.en.pageTitle);
  expect(searches.map((url) => url.searchParams.get("lang"))).toEqual(["en"]);
});
