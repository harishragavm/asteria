import React from 'react';
import { Link } from 'react-router-dom';
import BrandLogo from '../components/common/BrandLogo';
import AsteriaMascot from '../components/mascot/AsteriaMascot';
import PrimaryButton from '../components/common/PrimaryButton';
import { ArrowLeft } from 'lucide-react';

export default function NotFoundPage() {
  return (
    <div className="not-found-screen">
      <header className="not-found-header">
        <BrandLogo size="md" showTagline={false} />
      </header>
      <main className="not-found-main" style={{ textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <AsteriaMascot
          page="forgot-password"
          variant="guide"
          mood="observing"
          speechText="Oops! Page not found ✦"
        />
        <h1 className="not-found-title font-serif" style={{ marginTop: '1.25rem' }}>Page not found</h1>
        <p className="not-found-text">
          The page you are looking for does not exist or has moved.
        </p>
        <div className="not-found-actions">
          <Link to="/login">
            <PrimaryButton variant="primary" icon={ArrowLeft}>
              Back to sign in
            </PrimaryButton>
          </Link>
        </div>
      </main>
    </div>
  );
}
