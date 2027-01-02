import React from 'react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  public state: State = { hasError: false, message: '' };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'Unexpected rendering error.' };
  }

  public componentDidCatch(error: Error): void {
    console.error('BeyondBaseline UI error:', error);
  }

  public render() {
    if (this.state.hasError) {
      return (
        <div className="max-w-lg mx-auto my-12 p-6 rounded-xl border space-y-3 text-center" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h2 className="text-base font-bold">Something went wrong rendering this view</h2>
          <p className="text-xs font-mono" style={{ color: 'var(--muted)' }}>{this.state.message}</p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="text-xs font-semibold px-4 py-2 rounded-lg cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            Reload App
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
