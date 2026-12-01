import { expect, test } from "vitest";
import { createApiClient, findTheses } from "./client";

function clientAnswering(status: number, body: unknown, requests: Request[] = []) {
  return createApiClient({
    baseUrl: "http://api.test",
    fetch: (request) => {
      requests.push(request);
      return Promise.resolve(Response.json(body, { status }));
    },
  });
}

test("findTheses sends the query and keeps the order of the API", async () => {
  const requests: Request[] = [];
  const theses = [
    { thesis_id: "fake-thesis-2", version: 1, score: 0.9 },
    { thesis_id: "fake-thesis-1", version: 3, score: 0.4 },
  ];
  const client = clientAnswering(200, { fingerprint: "fake-fingerprint", theses }, requests);

  expect(await findTheses(client, "fake query")).toEqual(theses);
  expect(requests.map((request) => new URL(request.url).searchParams.get("q"))).toEqual([
    "fake query",
  ]);
});

test("findTheses fails with the status when the API refuses the query", async () => {
  const client = clientAnswering(400, { detail: "The query is empty." });

  await expect(findTheses(client, "")).rejects.toThrow("answered 400");
});
