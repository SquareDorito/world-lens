# Design System — world-lens

> Generated via **Tone** (`editorial` / `cool-alabaster` / `indigo-sage` / default `light`).
> AI coding agents MUST follow this specification for all UI, dashboard, and frontend changes in this repository.

## 1. Aesthetic Direction: Swiss Editorial
- **Intent:** Warm newsprint paper / espresso dark, crisp 1px ink rules, editorial serif headlines.
- **References:** Financial Times, Monocle, Swiss International Style
- **Color Modes:** Paired **Light** (`Cool Alabaster`) & **Dark** (`Nordic Slate`), defaulting to `light`. Switchable via `data-theme="light"|"dark"` or automatic `prefers-color-scheme`.

## 2. Non-Negotiable Anti-AI-Slop Rules
- **NO** generic dark-navy + neon-cyan/purple gradients, glassmorphic blur cards, or glowing drop shadows.
- **NO** decorative emojis in headings, buttons, or KPI cards—use typographic hierarchy and crisp rules instead.
- **NO** wall-of-tables layouts; group related information into scannable cards/tabs with drill-down drawers.
- **ALWAYS** use `font-variant-numeric: tabular-nums` and `--font-mono` for prices, percentages, counts, and timestamps.
- **ALWAYS** reserve `--positive` and `--negative` strictly for directional metrics/P&L, never decorative backgrounds.

## 3. Color Tokens (Import `design/tokens.css`)
| Token | Light (`Cool Alabaster`) | Dark (`Nordic Slate`) | Usage |
|---|---|---|---|
| `--bg` | `#F7F9FB` | `#0D1117` | Page canvas background |
| `--surface` | `#FFFFFF` | `#141A23` | Primary card / panel surface |
| `--surface-alt` | `#EDF1F6` | `#1C2430` | Secondary wells, hover rows, inputs |
| `--ink` | `#0F172A` | `#E6EDF6` | Primary text & crisp rules |
| `--ink-muted` | `#5B677B` | `#8B98AC` | Labels, timestamps, metadata |
| `--border` | `#DCE3EC` | `#263142` | Structural hairlines & table dividers |
| `--accent` | `#2B4C7E` | `#6E95D0` | Primary interactive action & active tab |
| `--positive` | `#2D6A4F` | `#5BB88A` | Gains, active buys, healthy checks |
| `--negative` | `#A63A3A` | `#DF6F6F` | Losses, sells, errors, risk alerts |
| `--warning` | `#9C6615` | `#DFA74A` | Cautions, resting orders, fee drag |

## 4. Typography & Hierarchy (Editorial Serif + Mono)
- **Display / Headings:** `"Iowan Old Style", "Palatino Linotype", Georgia, serif` (weight `600`, tracking `-0.02em`)
- **Body / UI:** `-apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif` (base size `14px`)
- **Data / Code / Metrics:** `"JetBrains Mono", "SF Mono", ui-monospace, Menlo, monospace` with `tabular-nums`

## 5. Geometry, Elevation & Density
- **Corners (Razor (0px)):** `--radius-sm: 0px`, `--radius-md: 0px`, `--radius-lg: 0px`
- **Elevation (Subtle Ambient Lift):** `border-width: 1px`, `box-shadow: 0 1px 2px rgba(0,0,0,0.06), 0 4px 12px rgba(0,0,0,0.04)`
- **Density (Spacious):** Card padding `22px`, table rows `11px 12px`, grid gap `18px`
- **Charts (Precision Line + Hairline Grid):** Crisp stroke, subtle dotted grid, exact axis labels.
