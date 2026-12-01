// @vitest-environment jsdom
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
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

  await screen.findByRole("link", { name: buildThesisHit("fake-thesis-1").title });
  expect(document.documentElement.lang).toBe("en");
  expect(document.title).toBe(catalogs.en.pageTitle);
  expect(requests.map((url) => url.searchParams.get("lang"))).toEqual(["en"]);
});

test("a failed search replaces the theses of the previous one with its message", async () => {
  const user = userEvent.setup();
  const statuses = [200, 503];
  const client = createApiClient({
    baseUrl: "http://api.test",
    fetch: () => {
      const status = statuses.shift() ?? 503;
      const found = buildSearchResponse([buildThesisHit("fake-thesis-1")]);
      return Promise.resolve(
        Response.json(status === 200 ? found : { detail: "Down." }, { status }),
      );
    },
  });
  render(<App client={client} />);

  await user.type(screen.getByRole("searchbox"), "first{Enter}");
  await screen.findByRole("link", { name: buildThesisHit("fake-thesis-1").title });
  await user.type(screen.getByRole("searchbox"), " second{Enter}");

  await waitFor(() => {
    expect(screen.getByRole("status").textContent).toBe(catalogs.cs.unavailable);
  });
  expect(screen.queryByRole("link")).toBeNull();
});

test("the answer to an older search does not replace the answer to a newer one", async () => {
  const user = userEvent.setup();
  const answers = new Map<string, (response: Response) => void>();
  const client = createApiClient({
    baseUrl: "http://api.test",
    fetch: (request) =>
      new Promise((resolve) => {
        answers.set(new URL(request.url).searchParams.get("q") ?? "", resolve);
      }),
  });
  render(<App client={client} />);
  const searchbox = screen.getByRole("searchbox");
  const older = buildThesisHit("fake-older");
  const newer = buildThesisHit("fake-newer");

  await user.type(searchbox, "older{Enter}");
  await user.clear(searchbox);
  await user.type(searchbox, "newer{Enter}");
  await waitFor(() => {
    expect([...answers.keys()]).toEqual(["older", "newer"]);
  });
  answers.get("newer")?.(Response.json(buildSearchResponse([newer])));
  await screen.findByRole("link", { name: newer.title });
  await act(async () => {
    answers.get("older")?.(Response.json(buildSearchResponse([older])));
    await Promise.resolve();
  });

  expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual([newer.title]);
});
