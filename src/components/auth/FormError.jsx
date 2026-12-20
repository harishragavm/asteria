import React from 'react';
import { AlertCircle, X } from 'lucide-react';

export default function FormError({
  error,
  title,
  onDismiss,
  className = ''
}) {
  if (!error) return null;

  return (
    <div className={`form-error-banner ${className}`} role="alert" aria-live="assertive">
      <div className="form-error-banner__icon" aria-hidden="true">
        <AlertCircle size={16} />
      </div>
      <div className="form-error-banner__content">
        {title && <span className="form-error-banner__title">{title}</span>}
        <span className="form-error-banner__text">{error}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="form-error-banner__dismiss"
          aria-label="Dismiss error notification"
        >
          <X size={14} />
        </button>
      )}
    </div>
  );
}
