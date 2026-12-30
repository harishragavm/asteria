import React from 'react';
import { Link } from 'react-router-dom';

export default function BrandLogo({
  size = 'md',
  showEmblem = true,
  showTagline = false,
  asLink = true,
  className = ''
}) {
  const sizeClasses = {
    sm: 'brand-logo--sm',
    md: 'brand-logo--md',
    lg: 'brand-logo--lg'
  };

  const content = (
    <div className={`brand-logo ${sizeClasses[size] || ''} ${className}`}>
      <div className="brand-logo__lockup">
        {showEmblem && (
          <span className="brand-logo__emblem" aria-hidden="true">
            <svg
              className="brand-logo__star"
              width="22"
              height="22"
              viewBox="0 0 24 24"
              fill="none"
              xmlns="http://www.w3.org/2008/svg"
            >
              {/* Refined 4-point star matching reference image */}
              <path
                d="M12 2C12 7.5 16.5 12 22 12C16.5 12 12 16.5 12 22C12 16.5 7.5 12 2 12C7.5 12 12 7.5 12 2Z"
                fill="currentColor"
              />
            </svg>
          </span>
        )}
        <span className="brand-logo__wordmark font-serif">ASTERIA</span>
      </div>
      {showTagline && (
        <span className="brand-logo__tagline font-sans">Personal Anime AI Friend</span>
      )}
    </div>
  );

  if (asLink) {
    return (
      <Link to="/login" className="brand-logo__link" aria-label="ASTERIA Home">
        {content}
      </Link>
    );
  }

  return content;
}
