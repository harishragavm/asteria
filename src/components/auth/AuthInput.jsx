import React, { forwardRef } from 'react';

const AuthInput = forwardRef(function AuthInput(
  {
    label,
    hideLabel = false,
    id,
    name,
    type = 'text',
    value,
    onChange,
    onFocus,
    onBlur,
    placeholder,
    error,
    helperText,
    required = false,
    disabled = false,
    autoComplete,
    autoFocus = false,
    icon: Icon,
    rightElement,
    className = '',
    inputClassName = '',
    ...props
  },
  ref
) {
  const inputId = id || name;
  const errorId = error ? `${inputId}-error` : undefined;
  const helperId = helperText ? `${inputId}-helper` : undefined;

  return (
    <div className={`form-field ${error ? 'form-field--error' : ''} ${className}`}>
      {label && !hideLabel && (
        <div className="form-field__label-row">
          <label htmlFor={inputId} className="form-field__label">
            {label}
            {required && <span className="form-field__required" aria-hidden="true">*</span>}
          </label>
        </div>
      )}

      <div className="form-field__input-wrap">
        {Icon && (
          <span className="form-field__leading-icon" aria-hidden="true">
            <Icon size={18} strokeWidth={1.5} />
          </span>
        )}

        <input
          ref={ref}
          id={inputId}
          name={name}
          type={type}
          value={value}
          onChange={onChange}
          onFocus={onFocus}
          onBlur={onBlur}
          placeholder={placeholder}
          required={required}
          disabled={disabled}
          autoComplete={autoComplete}
          autoFocus={autoFocus}
          aria-label={hideLabel && label ? label : undefined}
          aria-invalid={Boolean(error)}
          aria-describedby={[errorId, helperId].filter(Boolean).join(' ') || undefined}
          className={`form-field__input ${Icon ? 'form-field__input--has-leading' : ''} ${
            rightElement ? 'form-field__input--has-trailing' : ''
          } ${inputClassName}`}
          {...props}
        />

        {rightElement && (
          <div className="form-field__trailing-element">{rightElement}</div>
        )}
      </div>

      {error ? (
        <p id={errorId} className="form-field__message form-field__message--error" role="alert">
          {error}
        </p>
      ) : helperText ? (
        <p id={helperId} className="form-field__message form-field__message--helper">
          {helperText}
        </p>
      ) : null}
    </div>
  );
});

export default AuthInput;
