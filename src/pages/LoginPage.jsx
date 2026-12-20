import React, { useState } from 'react';
import { Link, useNavigate, useLocation } from 'react-router-dom';
import AuthLayout from '../components/auth/AuthLayout';
import AuthInput from '../components/auth/AuthInput';
import PasswordInput from '../components/auth/PasswordInput';
import FormError from '../components/auth/FormError';
import { useAuth } from '../hooks/useAuth';
import { Mail, Lock, ArrowRight } from 'lucide-react';

export default function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const { login, authError, clearError } = useAuth();

  const [formData, setFormData] = useState({
    email: '',
    password: ''
  });

  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [isFocused, setIsFocused] = useState(false);
  const [isSuccess, setIsSuccess] = useState(false);

  const destination = location.state?.from?.pathname || '/dashboard';

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: value
    }));

    if (fieldErrors[name]) {
      setFieldErrors((prev) => ({ ...prev, [name]: '' }));
    }
    if (authError) {
      clearError();
    }
  };

  const validate = () => {
    const errors = {};
    if (!formData.email.trim()) {
      errors.email = 'Email address is required.';
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(formData.email.trim())) {
      errors.email = 'Please enter a valid email address.';
    }

    if (!formData.password) {
      errors.password = 'Password is required.';
    }

    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!validate()) return;

    setLoading(true);
    try {
      const result = await login(formData.email, formData.password, true);
      if (result.success) {
        setIsSuccess(true);
        setTimeout(() => {
          navigate(destination, { replace: true });
        }, 500);
      }
    } finally {
      setLoading(false);
    }
  };

  // Determine mascot mood based on page state
  const mascotMood = isSuccess ? 'celebrating' : isFocused ? 'observing' : 'idle';

  return (
    <AuthLayout
      page="login"
      greeting="Hi, I'm"
      brandName="ASTERIA."
      mascotMood={mascotMood}
      mascotSpeech={isSuccess ? 'Welcome back! ✦' : null}
    >
      <h2 className="auth-form-title">Sign In</h2>

      <FormError error={authError} onDismiss={clearError} />

      <form onSubmit={handleSubmit} className="auth-form" noValidate>
        <AuthInput
          label="Email address"
          hideLabel={true}
          id="email"
          name="email"
          type="email"
          value={formData.email}
          onChange={handleChange}
          onFocus={() => setIsFocused(true)}
          onBlur={() => setIsFocused(false)}
          placeholder=""
          icon={Mail}
          required
          autoComplete="email"
          autoFocus
          error={fieldErrors.email}
        />

        <PasswordInput
          label="Password"
          hideLabel={true}
          id="password"
          name="password"
          value={formData.password}
          onChange={handleChange}
          onFocus={() => setIsFocused(true)}
          onBlur={() => setIsFocused(false)}
          placeholder=""
          icon={Lock}
          required
          autoComplete="current-password"
          error={fieldErrors.password}
        />

        <div className="auth-options-row">
          <Link to="/forgot-password" className="auth-inline-link">
            Forgot password?
          </Link>
        </div>

        <button
          type="submit"
          className="auth-submit-btn font-sans"
          disabled={loading}
        >
          {loading ? (
            <span>Signing in...</span>
          ) : (
            <>
              <span>Sign In</span>
              <ArrowRight size={16} aria-hidden="true" />
            </>
          )}
        </button>
      </form>

      <div className="auth-footer-prompt">
        <span className="auth-footer-prompt__text">Don&apos;t have an account?</span>{' '}
        <Link to="/register" className="auth-footer-prompt__link">
          Create Account
        </Link>
      </div>
    </AuthLayout>
  );
}
