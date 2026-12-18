/**
 * Supabase browser client — the only place a session is created.
 *
 * It issues the access token that lib/api.ts sends as `Authorization: Bearer`.
 * The backend verifies that token against this project's public JWKS, so the
 * project ref here and AUTH__SUPABASE_PROJECT_REF in src/config.py must match
 * or every request 401s.
 */

import { createClient } from "@supabase/supabase-js";

const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

/** False when the env vars are absent — the UI then explains itself instead of crashing. */
export const isSupabaseConfigured = Boolean(url && anonKey);

export const supabase = createClient(url ?? "http://localhost", anonKey ?? "missing-anon-key", {
  auth: {
    // Keep the session in localStorage and refresh the access token before it
    // expires (Supabase default: 1 hour), so long sessions don't start 401ing.
    persistSession: true,
    autoRefreshToken: true,
    detectSessionInUrl: true,
  },
});
