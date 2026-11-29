import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { useFocusTrap } from "./keys";
import { ErrorBox } from "./ui";

/** Asks for the server's token (set with `fewshot serve --token`); the server keeps it in a cookie.
 * A dialog over the app, so a session that ends mid-use keeps everything shown (prediction results,
 * evaluations, the page itself) for when ``onSignedIn`` is called. */
export default function SignIn({ again, onSignedIn }: { again: boolean; onSignedIn: () => void }) {
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useFocusTrap(box);
  // Closed, focus goes back where it was (the dialog opens when a request is refused, not always
  // from a control), or if that is gone, to the page's content rather than nowhere.
  const opener = useRef(document.activeElement); // read on the first render, before autoFocus moves it
  // A moment after the cleanup, and only if the dialog wasn't mounted again meanwhile: in
  // React.StrictMode, which mounts it twice, the first cleanup would take the focus from the token.
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    const prev = opener.current;
    return () => {
      mounted.current = false;
      setTimeout(() => {
        if (mounted.current || (document.activeElement && document.activeElement !== document.body)) return; // or focused elsewhere since
        const back = prev instanceof HTMLElement && prev.isConnected && prev !== document.body ? prev : document.querySelector("main");
        back?.focus();
      }, 0);
    };
  }, []);
  return (
    <div className="modal-backdrop">
      <div ref={box} className="modal sign-in" role="dialog" aria-modal="true" aria-labelledby="sign-in-title">
        <form
          className="col"
          onSubmit={(e) => {
            e.preventDefault();
            setBusy(true);
            api.login(token).then(
              () => { setBusy(false); setToken(""); onSignedIn(); },
              (err: unknown) => { setBusy(false); setError(err instanceof Error ? err.message : String(err)); },
            );
          }}
        >
          <h2 className="modal-title" id="sign-in-title">Sign in</h2>
          <p className="muted">
            {again ? "Your session has ended. " : ""}Enter the token the server was started with.
          </p>
          <ErrorBox error={error} onClose={() => { setError(null); }} />
          <label>
            <span>Token</span>
            <input type="password" autoComplete="current-password" value={token} onChange={(e) => { setToken(e.target.value); }} required autoFocus />
          </label>
          <button type="submit" disabled={busy || !token}>{busy ? "Signing in…" : "Sign in"}</button>
        </form>
      </div>
    </div>
  );
}
