import { expect, test } from "@playwright/test";
import type { components } from "../src/api/schema";

type SearchResponse = components["schemas"]["SearchResponse"];

test("a search lists the theses that the API found", async ({ page }) => {
  const queries: (string | null)[] = [];
  const found: SearchResponse = {
    fingerprint: "fake-fingerprint",
    theses: [
      { thesis_id: "fake-thesis-2", version: 1, score: 0.9 },
      { thesis_id: "fake-thesis-1", version: 3, score: 0.4 },
    ],
  };
  await page.route(
    (url) => url.pathname === "/v1/search",
    (route) => {
      queries.push(new URL(route.request().url()).searchParams.get("q"));
      return route.fulfill({ json: found });
    },
  );

  await page.goto("/");
  await page.getByRole("searchbox").fill("fake query");
  await page.getByRole("searchbox").press("Enter");

  await expect(page.getByRole("listitem")).toHaveText(["fake-thesis-2", "fake-thesis-1"]);
  expect(queries).toEqual(["fake query"]);
});
