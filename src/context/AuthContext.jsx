import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import * as authService from '../services/authService';
import { isBackendConfigured } from '../services/apiClient';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const [authError, setAuthError] = useState(null);

  // Initialize session on mount
  useEffect(() => {
    let mounted = true;

    async function initAuth() {
      try {
        const currentUser = await authService.getCurrentUser();
        if (mounted) {
          setUser(currentUser);
          setAuthError(null);
        }
      } catch (err) {
        console.error('Failed to restore session:', err);
        if (mounted) {
          setUser(null);
          if (err?.errorKind === 'unreachable' || err?.errorKind === 'timeout' || err?.errorKind === 'network_error') {
            setAuthError(err.message);
          }
        }
      } finally {
        if (mounted) {
          setLoading(false);
        }
      }
    }

    initAuth();

    return () => {
      mounted = false;
    };
  }, []);

  const clearError = useCallback(() => {
    setAuthError(null);
  }, []);

  const login = useCallback(async (email, password, rememberMe = false) => {
    setAuthError(null);
    const result = await authService.loginWithEmail(email, password, rememberMe);
    if (!result.success) {
      setAuthError(result.error);
      return result;
    }
    setUser(result.user);
    return result;
  }, []);

  const register = useCallback(async (name, email, password) => {
    setAuthError(null);
    const result = await authService.registerWithEmail(name, email, password);
    if (!result.success) {
      setAuthError(result.error);
      return result;
    }
    setUser(result.user);
    return result;
  }, []);

  const loginWithGoogle = useCallback(async () => {
    setAuthError(null);
    const result = await authService.loginWithGoogle();
    if (!result.success && !result.redirecting) {
      // Don't necessarily set authError if it returned requiresConfiguration - return result so UI modal can display
      return result;
    }
    return result;
  }, []);

  const logout = useCallback(async () => {
    await authService.logout();
    setUser(null);
    setAuthError(null);
  }, []);

  const requestPasswordReset = useCallback(async (email) => {
    setAuthError(null);
    return await authService.requestPasswordReset(email);
  }, []);

  const value = {
    user,
    isAuthenticated: Boolean(user),
    loading,
    authError,
    clearError,
    login,
    register,
    loginWithGoogle,
    logout,
    requestPasswordReset,
    isBackendConnected: isBackendConfigured()
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

export default AuthContext;
