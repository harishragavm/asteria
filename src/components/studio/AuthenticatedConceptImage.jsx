import React, { useEffect, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import { fetchProtectedConceptImageUrl } from '../../services/studioService';

/**
 * Renders a protected concept image asset fetched via authenticated Bearer/cookie API request,
 * managing object URL creation and revocation safely on unmount or source change.
 */
export default function AuthenticatedConceptImage({
  src,
  alt = 'Approved character concept',
  style = {},
  className = '',
  compactFallbackText = null
}) {
  const [objectUrl, setObjectUrl] = useState(null);
  const [loading, setLoading] = useState(Boolean(src));
  const [errorMsg, setErrorMsg] = useState(null);

  useEffect(() => {
    let active = true;
    let createdObjectUrl = null;

    if (!src) {
      setObjectUrl(null);
      setLoading(false);
      setErrorMsg('No concept preview image available.');
      return () => {};
    }

    setLoading(true);
    setErrorMsg(null);

    fetchProtectedConceptImageUrl(src).then((res) => {
      if (!active) {
        if (res.isObjectUrl && res.objectUrl) {
          URL.revokeObjectURL(res.objectUrl);
        }
        return;
      }

      if (res.objectUrl) {
        if (res.isObjectUrl) {
          createdObjectUrl = res.objectUrl;
        }
        setObjectUrl(res.objectUrl);
        setErrorMsg(null);
      } else {
        setObjectUrl(null);
        if (res.status === 401) {
          setErrorMsg('Sign in again to load this protected concept image (401).');
        } else if (res.status === 403) {
          setErrorMsg('Access denied for this concept image (403).');
        } else if (res.status === 404) {
          setErrorMsg('Concept image file is missing on the server (404).');
        } else {
          setErrorMsg(res.error || 'Unable to load concept image.');
        }
      }
      setLoading(false);
    });

    return () => {
      active = false;
      if (createdObjectUrl) {
        URL.revokeObjectURL(createdObjectUrl);
      }
    };
  }, [src]);

  if (loading) {
    if (compactFallbackText) {
      return (
        <span style={{ fontFamily: 'var(--font-serif)', fontWeight: 600 }}>
          {compactFallbackText}
        </span>
      );
    }
    return (
      <div
        className={className}
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: 160,
          color: '#77786F',
          fontSize: '0.8125rem',
          gap: '0.5rem',
          ...style
        }}
      >
        <div className="btn__spinner" style={{ width: 16, height: 16, borderTopColor: '#252623' }} />
        <span>Loading concept artwork...</span>
      </div>
    );
  }

  if (errorMsg || !objectUrl) {
    if (compactFallbackText) {
      return (
        <span style={{ fontFamily: 'var(--font-serif)', fontWeight: 600 }}>
          {compactFallbackText}
        </span>
      );
    }
    return (
      <div
        role="alert"
        className={className}
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '1.25rem',
          textAlign: 'center',
          color: '#732A20',
          background: '#FDF5F4',
          border: '1px solid #EAD0CC',
          borderRadius: '10px',
          fontSize: '0.8125rem',
          gap: '0.4rem',
          minHeight: 160,
          ...style
        }}
      >
        <AlertCircle size={20} color="#B84A3A" />
        <span>{errorMsg || 'Concept preview unavailable.'}</span>
      </div>
    );
  }

  return <img src={objectUrl} alt={alt} style={style} className={className} />;
}
