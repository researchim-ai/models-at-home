import path from 'path'

export const NATIVE_APP_DIRECTORY = 'models-at-home-studio'

/** Heavy runtimes belong in local application data, never Roaming/Program Files. */
export function managedRuntimeRoot(options: {
  platform: NodeJS.Platform; home: string; userData: string; env: NodeJS.ProcessEnv
}): string {
  const {platform,home,userData,env}=options
  if(platform==='win32') {
    const local=env.LOCALAPPDATA && path.win32.isAbsolute(env.LOCALAPPDATA)
      ? env.LOCALAPPDATA : path.win32.join(home,'AppData','Local')
    return path.win32.join(local,NATIVE_APP_DIRECTORY,'runtimes')
  }
  if(platform==='linux') {
    const data=env.XDG_DATA_HOME && path.posix.isAbsolute(env.XDG_DATA_HOME)
      ? env.XDG_DATA_HOME : path.posix.join(home,'.local','share')
    return path.posix.join(data,NATIVE_APP_DIRECTORY,'runtimes')
  }
  return path.join(userData,'runtimes')
}

export function environmentPython(folder: string, platform = process.platform): string {
  return platform==='win32' ? path.win32.join(folder,'Scripts','python.exe') : path.posix.join(folder,'bin','python')
}

/** Avoid activating a shell/registry alias; all subprocesses receive absolute paths. */
export function cleanPythonEnvironment(source: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const env={...source}
  for(const key of Object.keys(env)) {
    if(/^(PYTHON|PIP_|UV_|CONDA_|VIRTUAL_ENV)/i.test(key))delete env[key]
  }
  return {...env,PYTHONNOUSERSITE:'1',PYTHONUNBUFFERED:'1',PYTHONUTF8:'1'}
}

export function needsNativeInstallation(mode: string, python: string | null, explicitlyConfigured: boolean): boolean {
  // An explicit custom interpreter must not silently be replaced on startup.
  return mode==='native' && !python && !explicitlyConfigured
}
