import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import AuthLayout from '../components/auth/AuthLayout';
import AuthInput from '../components/auth/AuthInput';
import PasswordInput from '../components/auth/PasswordInput';
import FormError from '../components/auth/FormError';
import { useAuth } from '../hooks/useAuth';
import { Mail, Lock, User, ArrowRight } from 'lucide-react';

export default function RegisterPage() {
  const navigate = useNavigate();
  const { register, authError, clearError } = useAuth();

  const [formData, setFormData] = useState({
    name: '',
    email: '',
    password: ''
  });

  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [isFocused, setIsFocused] = useState(false);
  const [isSuccess, setIsSuccess] = useState(false);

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

    if (!formData.name.trim()) {
      errors.name = 'Full name is required.';
    } else if (formData.name.trim().length < 2) {
      errors.name = 'Please enter your full name.';
    }

    if (!formData.email.trim()) {
      errors.email = 'Email address is required.';
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(formData.email.trim())) {
      errors.email = 'Please enter a valid email address.';
    }

    if (!formData.password) {
      errors.password = 'Password is required.';
    } else if (formData.password.length < 8) {
      errors.password = 'Password must be at least 8 characters.';
    }

    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!validate()) return;

    setLoading(true);
    try {
      const result = await register(formData.name, formData.email, formData.password);
      if (result.success) {
        setIsSuccess(true);
        setTimeout(() => {
          navigate('/dashboard', { replace: true });
        }, 500);
      }
    } finally {
      setLoading(false);
    }
  };

  const mascotMood = isSuccess ? 'celebrating' : isFocused ? 'observing' : 'welcome';

  return (
    <AuthLayout
      page="register"
      greeting="Join"
      brandName="ASTERIA."
      mascotMood={mascotMood}
      mascotSpeech={isSuccess ? 'Welcome to Asteria! ✦' : 'Glad you are here!'}
    >
      <h2 className="auth-form-title">Create Account</h2>

      <FormError error={authError} onDismiss={clearError} />

      <form onSubmit={handleSubmit} className="auth-form" noValidate>
        <AuthInput
          label="Full name"
          hideLabel={true}
          id="name"
          name="name"
          type="text"
          value={formData.name}
          onChange={handleChange}
          onFocus={() => setIsFocused(true)}
          onBlur={() => setIsFocused(false)}
          placeholder=""
          icon={User}
          required
          autoComplete="name"
          autoFocus
          error={fieldErrors.name}
        />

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
          autoComplete="new-password"
          error={fieldErrors.password}
        />

        <button
          type="submit"
          className="auth-submit-btn font-sans"
          disabled={loading}
          style={{ marginTop: '0.25rem' }}
        >
          {loading ? (
            <span>Creating account...</span>
          ) : (
            <>
              <span>Create Account</span>
              <ArrowRight size={16} aria-hidden="true" />
            </>
          )}
        </button>
      </form>

      <div className="auth-footer-prompt">
        <span className="auth-footer-prompt__text">Already have an account?</span>{' '}
        <Link to="/login" className="auth-footer-prompt__link">
          Sign In
        </Link>
      </div>
    </AuthLayout>
  );
}
