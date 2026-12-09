import type { Role } from "../api/types";
import type { ThemeChoice } from "../hooks/hooks";
import { BooksIcon, LogoIcon, MonitorIcon, MoonIcon, SunIcon } from "./Icons";

export const ROLE_LABEL: Record<Role, string> = { all: "Employee", hr: "HR" };
export const ROLE_SCOPE: Record<Role, string> = {
  all: "all-staff documents",
  hr: "all-staff and HR-only documents",
};

interface Props {
  role: Role;
  onRole(role: Role): void;
  theme: ThemeChoice;
  onTheme(theme: ThemeChoice): void;
  onOpenDocuments(): void;
  notice: string | null;
}

const NEXT_THEME: Record<ThemeChoice, ThemeChoice> = { system: "light", light: "dark", dark: "system" };
const THEME_NAME: Record<ThemeChoice, string> = { system: "System", light: "Light", dark: "Dark" };

export function Header({ role, onRole, theme, onTheme, onOpenDocuments, notice }: Props) {
  return (
    <header className="app-header">
      <div className="header-inner">
        <div className="brand">
          <LogoIcon />
          <div>
            <h1>Nexora Policy Assistant</h1>
            <p className="brand-sub">Answers from company policy documents, with sources</p>
          </div>
        </div>

        <div className="header-controls">
          <fieldset className="role-switch">
            <legend>Ask as</legend>
            {(["all", "hr"] as Role[]).map((r) => (
              <label key={r} className={role === r ? "role-option is-on" : "role-option"}>
                <input type="radio" name="role" value={r} checked={role === r}
                       onChange={() => onRole(r)} />
                <span>{ROLE_LABEL[r]}</span>
              </label>
            ))}
          </fieldset>

          <button type="button" className="icon-button" onClick={onOpenDocuments}>
            <BooksIcon /><span className="label-narrow-sr">Documents</span>
          </button>

          <button type="button" className="icon-button" onClick={() => onTheme(NEXT_THEME[theme])}
                  aria-label={`Theme: ${THEME_NAME[theme]}. Switch to ${THEME_NAME[NEXT_THEME[theme]]}`}>
            {theme === "light" ? <SunIcon /> : theme === "dark" ? <MoonIcon /> : <MonitorIcon />}
            <span className="hide-narrow" aria-hidden="true">{THEME_NAME[theme]}</span>
          </button>
        </div>
      </div>
      <p className="role-scope">
        Asking as <strong>{ROLE_LABEL[role]}</strong>: answers use {ROLE_SCOPE[role]}.
        <span className="muted"> Role choice is a demo stand-in for real sign-in.</span>
      </p>
      <div className="notice-slot" role="status" aria-live="polite">
        {notice && <p className="notice">{notice}</p>}
      </div>
    </header>
  );
}
