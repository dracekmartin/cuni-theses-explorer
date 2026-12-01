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

  expect(await findTheses(client, "fake query", "en")).toEqual(theses);
  expect(requests.map((request) => new URL(request.url).searchParams.toString())).toEqual([
    "q=fake+query&lang=en",
  ]);
});

test("findTheses fails with the status when the API refuses the query", async () => {
  const client = buildClientAnswering(400, { detail: "The query is empty." });

  await expect(findTheses(client, "", "cs")).rejects.toThrow("answered 400");
});
