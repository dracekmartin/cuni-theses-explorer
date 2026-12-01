import createClient, { type Client, type ClientOptions } from "openapi-fetch";
import type { Language } from "../texts";
import type { components, paths } from "./schema";

export type ApiClient = Client<paths>;
export type ThesisHit = components["schemas"]["ThesisHit"];

/** Without options, the client sends its requests to the server that delivered the page. */
export function createApiClient(options?: ClientOptions): ApiClient {
  return createClient<paths>(options);
}

/** What a search ended with: the theses found, best first, or why the API gave none. */
export type SearchOutcome =
  { kind: "found"; theses: ThesisHit[] } | { kind: "refused" } | { kind: "unavailable" };

/**
 * Return what the API found for the query. The returned promise never rejects.
 *
 * `refused` means a 400: the API rejects the query itself, so the same query fails again.
 * Every other failure is `unavailable`: another status, a server out of reach, or a body
 * that is not JSON, such as the page of a server that answers without the API behind it.
 */
export async function findTheses(
  client: ApiClient,
  query: string,
  language: Language,
): Promise<SearchOutcome> {
  const answer = await client
    .GET("/v1/search", { params: { query: { q: query, lang: language } } })
    .catch(() => null);
  if (answer === null) {
    return { kind: "unavailable" };
  }
  if (answer.data !== undefined) {
    return { kind: "found", theses: answer.data.theses };
  }
  return answer.response.status === 400 ? { kind: "refused" } : { kind: "unavailable" };
}
