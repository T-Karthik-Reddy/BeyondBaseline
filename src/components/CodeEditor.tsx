import React, { useEffect, useRef } from 'react';
// Only what the workspace needs. The full package adds about 80 languages nobody opens here.
import * as monaco from 'monaco-editor/editor/editor.api.js';
// Import only the editor features this workbench uses (drops heavy unused contribs like
// inlineCompletions, colorPicker, semanticTokens, inlayHints, codelens, stickyScroll, gpu).
import 'monaco-editor/editor/browser/widget/codeEditor/codeEditorWidget.js';
import 'monaco-editor/editor/browser/widget/diffEditor/diffEditor.contribution.js';
import 'monaco-editor/editor/contrib/bracketMatching/browser/bracketMatching.js';
import 'monaco-editor/editor/contrib/clipboard/browser/clipboard.js';
import 'monaco-editor/editor/contrib/comment/browser/comment.js';
import 'monaco-editor/editor/contrib/contextmenu/browser/contextmenu.js';
import 'monaco-editor/editor/contrib/cursorUndo/browser/cursorUndo.js';
import 'monaco-editor/editor/contrib/find/browser/findController.js';
import 'monaco-editor/editor/contrib/folding/browser/folding.js';
import 'monaco-editor/editor/contrib/indentation/browser/indentation.js';
import 'monaco-editor/editor/contrib/lineSelection/browser/lineSelection.js';
import 'monaco-editor/editor/contrib/linesOperations/browser/linesOperations.js';
import 'monaco-editor/editor/contrib/multicursor/browser/multicursor.js';
import 'monaco-editor/editor/contrib/wordHighlighter/browser/wordHighlighter.js';
import 'monaco-editor/editor/contrib/wordOperations/browser/wordOperations.js';
import 'monaco-editor/languages/definitions/python/register.js';
import 'monaco-editor/languages/definitions/sql/register.js';

// Self-hosted local Monaco worker (zero CDN dependency, works 100% offline!)
if (!(self as unknown as { MonacoEnvironment?: unknown }).MonacoEnvironment) {
  (self as unknown as { MonacoEnvironment: monaco.Environment }).MonacoEnvironment = {
    getWorker() {
      return new Worker(new URL('./editorWorker.ts', import.meta.url), {
        type: 'module',
      });
    },
  };
}

let bbThemesRegistered = false;

function ensureThemes() {
  if (bbThemesRegistered) return;
  bbThemesRegistered = true;

  monaco.editor.defineTheme('bb-paper', {
    base: 'vs',
    inherit: true,
    rules: [
      { token: 'comment', foreground: '6B7280' },
      { token: 'keyword', foreground: 'C2410C' },
      { token: 'string', foreground: '166534' },
      { token: 'number', foreground: '0B0F14' },
      { token: 'type', foreground: '9A3412' },
    ],
    colors: {
      'editor.background': '#FFFFFF',
      'editorGutter.background': '#FAFAF7',
      'editor.foreground': '#0B0F14',
      'editor.lineHighlightBackground': '#F3F2EC',
      'editor.selectionBackground': '#FFEDE8',
      'editor.inactiveSelectionBackground': '#F3F2EC',
      'editorCursor.foreground': '#FF5C1A',
      'editorLineNumber.foreground': '#8A8E94',
      'editorLineNumber.activeForeground': '#0B0F14',
      'editorIndentGuide.background1': '#ECEAE2',
      'editorWidget.background': '#FFFFFF',
      'editorWidget.border': '#DDDAD0',
    },
  });

  monaco.editor.defineTheme('bb-carbon', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      { token: 'comment', foreground: '9CA3AF' },
      { token: 'keyword', foreground: 'FF8A5B' },
      { token: 'string', foreground: '4ADE80' },
      { token: 'number', foreground: 'FAFAF7' },
      { token: 'type', foreground: 'FBBF24' },
    ],
    colors: {
      'editor.background': '#141920',
      'editorGutter.background': '#0B0F14',
      'editor.foreground': '#FAFAF7',
      'editor.lineHighlightBackground': '#1B212A',
      'editor.selectionBackground': '#2C1810',
      'editor.inactiveSelectionBackground': '#1B212A',
      'editorCursor.foreground': '#FF5C1A',
      'editorLineNumber.foreground': '#5B5F65',
      'editorLineNumber.activeForeground': '#FAFAF7',
      'editorIndentGuide.background1': '#232A35',
      'editorWidget.background': '#141920',
      'editorWidget.border': '#2D3136',
    },
  });
}

const EDITOR_FONT_FAMILY = "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace";

interface CodeEditorProps {
  value: string;
  originalValue?: string;
  language?: string;
  diffMode?: boolean;
  wordWrap?: boolean;
  isDark: boolean;
  onChange?: (next: string) => void;
  path?: string;
}

export const CodeEditor: React.FC<CodeEditorProps> = ({
  value,
  originalValue = '',
  language = 'python',
  diffMode = false,
  wordWrap = false,
  isDark,
  onChange,
  path = 'file.py',
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const editorRef = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const diffRef = useRef<monaco.editor.IStandaloneDiffEditor | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  const themeName = isDark ? 'bb-carbon' : 'bb-paper';

  useEffect(() => {
    ensureThemes();
    monaco.editor.setTheme(themeName);
  }, [themeName]);

  useEffect(() => {
    editorRef.current?.updateOptions({ wordWrap: wordWrap ? 'on' : 'off' });
  }, [wordWrap]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    ensureThemes();

    if (diffMode) {
      const diffEditor = monaco.editor.createDiffEditor(host, {
        readOnly: true,
        automaticLayout: true,
        minimap: { enabled: false },
        fontFamily: EDITOR_FONT_FAMILY,
        fontSize: 13,
        lineHeight: 20,
        scrollBeyondLastLine: false,
        renderSideBySide: true,
        theme: themeName,
      });
      const origModel = monaco.editor.createModel(originalValue, language);
      const modModel = monaco.editor.createModel(value, language);
      diffEditor.setModel({ original: origModel, modified: modModel });
      diffRef.current = diffEditor;
      return () => {
        diffEditor.dispose();
        origModel.dispose();
        modModel.dispose();
        diffRef.current = null;
      };
    }

    const editor = monaco.editor.create(host, {
      value,
      language,
      automaticLayout: true,
      minimap: { enabled: false },
      fontFamily: EDITOR_FONT_FAMILY,
      fontSize: 13,
      lineHeight: 21,
      tabSize: 4,
      insertSpaces: true,
      scrollBeyondLastLine: false,
      padding: { top: 10, bottom: 10 },
      smoothScrolling: true,
      theme: themeName,
      wordWrap: wordWrap ? 'on' : 'off',
    });
    const sub = editor.onDidChangeModelContent(() => {
      onChangeRef.current?.(editor.getValue());
    });
    editorRef.current = editor;
    return () => {
      sub.dispose();
      editor.dispose();
      editorRef.current = null;
    };
    // Re-create cleanly only when switching diffMode or file path/language
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diffMode, path, language]);

  // Keep external updates (reset to starter, load from GitHub sync) in sync
  useEffect(() => {
    if (diffMode && diffRef.current) {
      const models = diffRef.current.getModel();
      if (models) {
        if (models.original.getValue() !== originalValue) models.original.setValue(originalValue);
        if (models.modified.getValue() !== value) models.modified.setValue(value);
      }
      return;
    }
    const ed = editorRef.current;
    if (ed && ed.getValue() !== value) {
      const pos = ed.getPosition();
      ed.setValue(value);
      if (pos) ed.setPosition(pos);
    }
  }, [value, originalValue, diffMode]);

  return <div ref={hostRef} className="w-full h-full min-h-[280px]" aria-label={`Code editor for ${path}`} />;
};
