import createClient, { type Client, type ClientOptions } from "openapi-fetch";
import type { Language } from "../texts";
import type { components, paths } from "./schema";

export type ApiClient = Client<paths>;
export type ThesisHit = components["schemas"]["ThesisHit"];

/** Without options, the client sends its requests to the server that delivered the page. */
export function createApiClient(options?: ClientOptions): ApiClient {
  return createClient<paths>(options);
}

/**
 * Return the theses that the API found for the query, best first.
 *
 * Throws an Error with the status when the API answers with an error.
 */
export async function findTheses(
  client: ApiClient,
  query: string,
  language: Language,
): Promise<ThesisHit[]> {
  const { data, response } = await client.GET("/v1/search", {
    params: { query: { q: query, lang: language } },
  });
  if (data === undefined) {
    throw new Error(`GET /v1/search answered ${String(response.status)}`);
  }
  return data.theses;
}
