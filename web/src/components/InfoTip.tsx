import React, { useState } from "react";

interface InfoTipProps {
  term?: string;
  body: string;
  align?: "left" | "center" | "right";
}

/**
 * Crisp Swiss Editorial tooltip trigger (? badge or dotted-underline term).
 * Accessible on both hover and keyboard focus.
 */
export const InfoTip: React.FC<InfoTipProps> = ({ term, body, align = "center" }) => {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="tip-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
    >
      {term ? (
        <button
          type="button"
          className="tip-term"
          onClick={() => setOpen((v) => !v)}
          aria-label={`Explain ${term}`}
        >
          {term}
        </button>
      ) : (
        <button
          type="button"
          className="tip-badge mono"
          onClick={() => setOpen((v) => !v)}
          aria-label="More information"
        >
          ?
        </button>
      )}
      {open && (
        <span role="tooltip" className={`tip-popover tip-${align}`}>
          {body}
        </span>
      )}
    </span>
  );
};
