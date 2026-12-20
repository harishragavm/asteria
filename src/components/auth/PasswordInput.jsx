import React, { useState, forwardRef } from 'react';
import { Eye, EyeOff, Lock } from 'lucide-react';
import AuthInput from './AuthInput';

const PasswordInput = forwardRef(function PasswordInput(
  {
    label = 'Password',
    hideLabel = false,
    id,
    name = 'password',
    value,
    onChange,
    onFocus,
    onBlur,
    placeholder = '',
    error,
    helperText,
    required = false,
    autoComplete = 'current-password',
    icon = Lock,
    className = '',
    ...props
  },
  ref
) {
  const [showPassword, setShowPassword] = useState(false);

  const toggleVisibility = () => {
    setShowPassword((prev) => !prev);
  };

  const toggleButton = (
    <button
      type="button"
      onClick={toggleVisibility}
      className="form-field__toggle-visibility"
      aria-label={showPassword ? 'Hide password' : 'Show password'}
      tabIndex={-1}
    >
      {showPassword ? (
        <EyeOff size={18} strokeWidth={1.5} />
      ) : (
        <Eye size={18} strokeWidth={1.5} />
      )}
    </button>
  );

  return (
    <AuthInput
      ref={ref}
      label={label}
      hideLabel={hideLabel}
      id={id || name}
      name={name}
      type={showPassword ? 'text' : 'password'}
      value={value}
      onChange={onChange}
      onFocus={onFocus}
      onBlur={onBlur}
      placeholder={placeholder}
      error={error}
      helperText={helperText}
      required={required}
      autoComplete={autoComplete}
      icon={icon}
      rightElement={toggleButton}
      className={className}
      {...props}
    />
  );
});

export default PasswordInput;
