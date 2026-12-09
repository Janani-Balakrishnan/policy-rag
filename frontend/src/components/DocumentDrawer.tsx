import { useEffect, useRef, useState } from "react";
import { fetchDocuments } from "../api/client";
import type { DocumentInfo, Role } from "../api/types";
import { ROLE_LABEL } from "./Header";
import { CloseIcon } from "./Icons";

const ROLE_NAME: Record<string, string> = { all: "Everyone", hr: "HR" };

/** The documents the current role can see (GET /documents, filtered in SQL). A native
 *  <dialog>: modal, focus stays inside, Escape closes it. */
export function DocumentDrawer({ open, role, onClose }: {
  open: boolean; role: Role; onClose(): void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [docs, setDocs] = useState<DocumentInfo[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === "function") dialog.showModal();
      else dialog.setAttribute("open", "");          // jsdom
    } else if (!open && dialog.open) {
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setDocs(null);
    setFailed(false);
    fetchDocuments(role, controller.signal)
      .then(setDocs)
      .catch((e) => { if (!controller.signal.aborted) setFailed(Boolean(e)); });
    return () => controller.abort();
  }, [open, role]);

  return (
    <dialog ref={ref} className="drawer" aria-labelledby="drawer-title"
            onClose={onClose} onCancel={onClose}>
      <div className="drawer-head">
        <h2 id="drawer-title">Document library</h2>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close document library">
          <CloseIcon />
        </button>
      </div>
      <p className="muted">Showing documents visible to: <strong>{ROLE_LABEL[role]}</strong>.
        Search only ever looks at these.</p>
      {failed && <p className="state-card state-error" role="alert">The document list could not be loaded.</p>}
      {!failed && docs === null && <p className="muted" role="status">Loading…</p>}
      {docs !== null && (
        <table className="doc-table">
          <caption className="visually-hidden">Documents visible to {ROLE_LABEL[role]}</caption>
          <thead>
            <tr><th scope="col">File</th><th scope="col" className="num">Pages</th>
              <th scope="col" className="num">Chunks</th><th scope="col">Visible to</th></tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.filename}>
                <th scope="row" className="doc-file">{d.filename}</th>
                <td className="num">{d.pages}</td>
                <td className="num">{d.chunks}</td>
                <td>{d.roles.map((r) => (
                  <span key={r} className={r === "hr" ? "tag tag-hr" : "tag"}>{ROLE_NAME[r] ?? r}</span>
                ))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {docs !== null && docs.length === 0 && <p className="muted">No documents yet.</p>}
    </dialog>
  );
}
