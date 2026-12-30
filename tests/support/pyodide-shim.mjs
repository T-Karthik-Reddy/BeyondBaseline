import { loadPyodide as load } from 'pyodide';

export const loadPyodide = () => load({ stdout: () => {}, stderr: () => {} });
