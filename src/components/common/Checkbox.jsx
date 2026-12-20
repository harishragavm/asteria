import React from 'react';
import { Check } from 'lucide-react';

export default function Checkbox({
  id,
  name,
  checked,
  onChange,
  label,
  disabled = false,
  error,
  className = ''
}) {
  const inputId = id || name || `checkbox-${Math.random().toString(36).substr(2, 9)}`;

  return (
    <div className={`checkbox-field ${error ? 'checkbox-field--error' : ''} ${className}`}>
      <label htmlFor={inputId} className="checkbox-field__label">
        <input
          id={inputId}
          name={name}
          type="checkbox"
          checked={checked}
          onChange={onChange}
          disabled={disabled}
          className="sr-only"
        />
        <span className={`checkbox-field__custom ${checked ? 'checkbox-field__custom--checked' : ''}`} aria-hidden="true">
          {checked && <Check size={12} strokeWidth={2.5} />}
        </span>
        <span className="checkbox-field__text">{label}</span>
      </label>
      {error && <span className="field-error-text">{error}</span>}
    </div>
  );
}
