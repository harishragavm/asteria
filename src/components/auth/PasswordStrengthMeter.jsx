import React, { useMemo } from 'react';

export default function PasswordStrengthMeter({ password = '' }) {
  const analysis = useMemo(() => {
    if (!password) {
      return { score: 0, label: '' };
    }

    const checks = [
      password.length >= 8,
      /[A-Z]/.test(password),
      /[0-9]/.test(password),
      /[^A-Za-z0-9]/.test(password)
    ];

    const score = checks.filter(Boolean).length;

    let label = 'Weak';
    if (score === 2) label = 'Fair';
    if (score === 3) label = 'Good';
    if (score >= 4) label = 'Strong';

    return { score, label };
  }, [password]);

  if (!password) return null;

  return (
    <div className={`password-meter score-${analysis.score}`} aria-live="polite">
      <div className="password-meter__bars" aria-hidden="true">
        {[1, 2, 3, 4].map((step) => {
          const isActive = analysis.score >= step;
          return (
            <div
              key={step}
              className={`password-meter__bar step-${step} ${isActive ? 'is-active' : ''}`}
            />
          );
        })}
      </div>
      <span className={`password-meter__label rating-${analysis.label.toLowerCase()}`}>
        {analysis.label}
      </span>
    </div>
  );
}
