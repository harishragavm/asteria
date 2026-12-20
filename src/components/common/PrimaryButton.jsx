import React from 'react';

export default function PrimaryButton({
  children,
  type = 'button',
  variant = 'primary', // 'primary' (brick red), 'ink' (pure ink), 'secondary' (outline), 'ghost'
  size = 'md',        // 'sm', 'md', 'lg'
  fullWidth = false,
  loading = false,
  disabled = false,
  onClick,
  icon: Icon,
  iconPosition = 'left',
  className = '',
  ...props
}) {
  const classes = [
    'btn',
    `btn--${variant}`,
    `btn--${size}`,
    fullWidth ? 'btn--full' : '',
    loading ? 'btn--loading' : '',
    className
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <button
      type={type}
      className={classes}
      disabled={disabled || loading}
      onClick={onClick}
      {...props}
    >
      {loading ? (
        <span className="btn__loading-content">
          <span className="btn__spinner" aria-hidden="true" />
          <span className="btn__loading-text">Processing...</span>
        </span>
      ) : (
        <span className="btn__inner">
          {Icon && iconPosition === 'left' && (
            <Icon className="btn__icon btn__icon--left" size={16} aria-hidden="true" />
          )}
          <span className="btn__label">{children}</span>
          {Icon && iconPosition === 'right' && (
            <Icon className="btn__icon btn__icon--right" size={16} aria-hidden="true" />
          )}
        </span>
      )}
    </button>
  );
}
