import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import AuthLayout from '../components/auth/AuthLayout';
import AuthInput from '../components/auth/AuthInput';
import FormError from '../components/auth/FormError';
import { useAuth } from '../hooks/useAuth';
import { Mail, ArrowLeft, ArrowRight, CheckCircle2 } from 'lucide-react';

export default function ForgotPasswordPage() {
  const { requestPasswordReset } = useAuth();

  const [email, setEmail] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [submittedEmail, setSubmittedEmail] = useState(null);
  const [isFocused, setIsFocused] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (!email.trim()) {
      setError('Email address is required.');
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Please enter a valid email address.');
      return;
    }

    setLoading(true);
    try {
      const result = await requestPasswordReset(email.trim());
      if (result.success) {
        setSubmittedEmail(email.trim());
      } else {
        setError(result.error || 'Failed to dispatch reset link.');
      }
    } finally {
      setLoading(false);
    }
  };

  const mascotMood = submittedEmail ? 'celebrating' : isFocused ? 'observing' : 'idle';

  return (
    <AuthLayout
      page="forgot-password"
      greeting="Reset"
      brandName="ASTERIA."
      mascotMood={mascotMood}
      mascotSpeech={submittedEmail ? 'Link sent! ✦' : 'I’ll help you back in!'}
    >
      {!submittedEmail ? (
        <>
          <h2 className="auth-form-title">Forgot Password</h2>

          <FormError error={error} onDismiss={() => setError('')} />

          <form onSubmit={handleSubmit} className="auth-form" noValidate>
            <AuthInput
              label="Email address"
              hideLabel={true}
              id="reset-email"
              name="email"
              type="email"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (error) setError('');
              }}
              onFocus={() => setIsFocused(true)}
              onBlur={() => setIsFocused(false)}
              placeholder=""
              icon={Mail}
              required
              autoComplete="email"
              autoFocus
            />

            <button
              type="submit"
              className="auth-submit-btn font-sans"
              disabled={loading}
              style={{ marginTop: '0.25rem' }}
            >
              {loading ? (
                <span>Sending link...</span>
              ) : (
                <>
                  <span>Send Reset Link</span>
                  <ArrowRight size={16} aria-hidden="true" />
                </>
              )}
            </button>
          </form>

          <div className="auth-footer-prompt">
            <Link to="/login" className="auth-inline-link" style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
              <ArrowLeft size={14} aria-hidden="true" />
              <span>Back to Sign In</span>
            </Link>
          </div>
        </>
      ) : (
        <div className="recovery-success-card" role="status">
          <div className="recovery-success-icon" aria-hidden="true">
            <CheckCircle2 size={24} />
          </div>

          <h2 className="auth-form-title" style={{ textAlign: 'center', marginBottom: '0.75rem' }}>
            Check your email
          </h2>

          <p className="recovery-success-message">
            We sent a password reset link to <strong>{submittedEmail}</strong>.
          </p>

          <Link to="/login" className="auth-submit-btn font-sans" style={{ textDecoration: 'none' }}>
            Return to Sign In
          </Link>
        </div>
      )}
    </AuthLayout>
  );
}
