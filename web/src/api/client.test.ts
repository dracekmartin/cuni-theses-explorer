import { expect, test } from "vitest";
import { buildSearchResponse, buildThesisHit } from "../testing/theses";
import { createApiClient, findTheses } from "./client";

function buildClientAnswering(status: number, body: unknown, requests: Request[] = []) {
  return createApiClient({
    baseUrl: "http://api.test",
    fetch: (request) => {
      requests.push(request);
      return Promise.resolve(Response.json(body, { status }));
    },
  });
}

test("findTheses sends the query and the language and keeps the order of the API", async () => {
  const requests: Request[] = [];
  const theses = [buildThesisHit("fake-thesis-2"), buildThesisHit("fake-thesis-1")];
  const client = buildClientAnswering(200, buildSearchResponse(theses), requests);

  expect(await findTheses(client, "fake query", "en")).toEqual({ kind: "found", theses });
  expect(requests.map((request) => new URL(request.url).searchParams.toString())).toEqual([
    "q=fake+query&lang=en",
  ]);
});

test("findTheses reports a query that the API refuses", async () => {
  const client = buildClientAnswering(400, { detail: "The query is empty." });

  expect(await findTheses(client, "", "cs")).toEqual({ kind: "refused" });
});

test.each([503, 500, 422])("findTheses reports the search unavailable on %i", async (status) => {
  const client = buildClientAnswering(status, { detail: "Made-up failure." });

  expect(await findTheses(client, "fake query", "cs")).toEqual({ kind: "unavailable" });
});

test("findTheses reports the search unavailable when a page comes instead of JSON", async () => {
  const client = createApiClient({
    baseUrl: "http://api.test",
    fetch: () =>
      Promise.resolve(
        new Response("<!doctype html><title>Made-up page</title>", {
          headers: { "Content-Type": "text/html" },
        }),
      ),
  });

  expect(await findTheses(client, "fake query", "cs")).toEqual({ kind: "unavailable" });
});

test("findTheses reports the search unavailable when the server cannot be reached", async () => {
  const client = createApiClient({
    baseUrl: "http://api.test",
    fetch: () => Promise.reject(new TypeError("fetch failed")),
  });

  expect(await findTheses(client, "fake query", "cs")).toEqual({ kind: "unavailable" });
});
