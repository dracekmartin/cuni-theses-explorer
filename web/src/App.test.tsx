// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { userEvent } from "@testing-library/user-event";
import { afterEach, expect, test } from "vitest";
import { createApiClient } from "./api/client";
import { App } from "./App";
import { buildSearchResponse, buildThesisHit } from "./testing/theses";
import { catalogs } from "./texts";

afterEach(cleanup);

function buildClientFindingOneThesis(requests: URL[]) {
  return createApiClient({
    baseUrl: "http://api.test",
    fetch: (request) => {
      requests.push(new URL(request.url));
      const found = buildSearchResponse([buildThesisHit("fake-thesis-1")]);
      return Promise.resolve(Response.json(found));
    },
  });
}

test("the page starts in Czech", () => {
  render(<App client={buildClientFindingOneThesis([])} />);

  expect(document.documentElement.lang).toBe("cs");
  expect(document.title).toBe(catalogs.cs.pageTitle);
  expect(screen.getByRole("searchbox", { name: catalogs.cs.query })).toBeDefined();
});

test("the switch changes the texts, the language of the page and the lang of a search", async () => {
  const user = userEvent.setup();
  const requests: URL[] = [];
  render(<App client={buildClientFindingOneThesis(requests)} />);

  await user.click(screen.getByRole("button", { name: catalogs.cs.switchLanguage }));
  await user.type(screen.getByRole("searchbox", { name: catalogs.en.query }), "fake query");
  await user.click(screen.getByRole("button", { name: catalogs.en.search }));

  expect((await screen.findByRole("listitem")).textContent).toBe("fake-thesis-1");
  expect(document.documentElement.lang).toBe("en");
  expect(document.title).toBe(catalogs.en.pageTitle);
  expect(requests.map((url) => url.searchParams.get("lang"))).toEqual(["en"]);
});
