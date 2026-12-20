# ASTERIA — 3D Character Conversational Platform

> **"Create and converse with realistic 3D digital human characters."**
> ASTERIA is a character-based conversational platform that generates lifelike 3D digital humans from uploaded reference photos, enabling natural voice, text, expression, and animation interactions in Tamil and English.

---

## 1. Design Direction: Clean & Restrained Minimalist UI

The visual identity follows a clean, generous whitespace layout with a restrained palette and refined typography.

### Restrained Color System

| Token | Hex Value | Role & Semantic Application |
| :--- | :--- | :--- |
| **Background** | `#F7F6F2` | Primary application canvas |
| **Main Text** | `#252623` | High-contrast body, titles, and primary action buttons |
| **Secondary Text** | `#77786F` | Subtitles, labels, and helper text |
| **Borders** | `#E6E5DF` | Hairline dividers, card outlines, and input borders |
| **Muted Sage** | `#A5AE9B` | Refined accent icons, status indicators, and subtle highlights |
| **White** | `#FFFFFF` | Form cards, dashboard sidebar, and modal surfaces |

No bright colors, neon accents, or colorful gradients are used.

---

## 2. Page Architectures

### 1. Login Page (`/login`)
- Clean split-screen composition:
  - **Left**: ASTERIA wordmark with subtle circular emblem, accompanied by a concise introduction to the 3D character platform.
  - **Right**: Compact white card containing Email, Password (with show/hide eye toggle), Forgot Password link, prominent "Sign In" button, and "Create Account" link.
- Avoids unnecessary descriptions and decorative illustrations.

### 2. Registration Page (`/register`)
- Compact and focused enrollment form:
  - Full Name, Email, Password.
  - "Create Account" primary button.
  - "Already have an account? Sign In" link.
  - No unnecessary checkboxes, confirm password duplication, or clutter.

### 3. Forgot Password Page (`/forgot-password`)
- Clean single-purpose view:
  - Short instruction text.
  - Email field.
  - "Send Reset Link" button.
  - "Back to Sign In" navigation link.
  - Minimal confirmation state displaying the destination address.

### 4. Dashboard (`/dashboard`)
- **Sidebar**:
  - ASTERIA logo at top left.
  - Minimal navigation: **Home / Overview**, **My Characters**, and **Settings**.
  - User profile at the bottom showing user initial avatar, name, email, and one-click sign-out.
- **Main Viewport**:
  - Simple personalized greeting: `Welcome, {firstName}.`
  - Concise welcome sentence: `Create and converse with realistic 3D digital human characters.`
  - Prominent **Create Your Character** card with generous whitespace, subtle sage icon, and clear action button.
  - **Character Studio Modal Placeholder**: Modal dialog previewing reference photo upload area, Tamil / English conversation language switch, and draft state.
  - Zero learning statistics, vocabulary cards, grammar progress, practice streaks, or fake user data.

---

## 3. Technical Verification & Architecture

- **React + Vite**: Built with modern React and clean CSS modules.
- **Backend / Authentication**: Preserves existing `AuthProvider`, JWT token storage, protected routes, and FastAPI backend contracts.
- **Accessibility**: Full keyboard tab navigation, visible focus rings, and screen-reader compliant labeling.
- **Build**: Passes `vite build` with zero warnings or errors.
