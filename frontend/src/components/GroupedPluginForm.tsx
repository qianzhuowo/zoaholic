import './GroupedPluginForm.css';

type Obj = Record<string, unknown>;
type Field = {
  path: string; label: string; kind: 'switch' | 'textarea' | 'text' | 'select' | 'multi' | 'number';
  choices?: string[]; when?: Record<string, unknown[]>; hint?: string; required?: boolean; min?: number; max?: number;
};
export type ConfigForm = {
  defaults: Obj; groups: {title: string; fields: Field[]}[];
  legacyKeys?: string[]; aliases?: {path: string; value: string; toggle: string}[];
};
const object = (v: unknown): v is Obj => !!v && typeof v === 'object' && !Array.isArray(v);
const get = (o: Obj, path: string) => path.split('.').reduce<unknown>((v, k) =>
  object(v) && Object.prototype.hasOwnProperty.call(v, k) ? v[k] : undefined, o);
function put(o: Obj, path: string, value: unknown): Obj {
  const [key, ...rest] = path.split('.');
  if (['__proto__', 'constructor', 'prototype'].includes(key)) throw Error('非法配置路径');
  const next = {...o};
  if (rest.length) value = put(object(o[key]) ? o[key] : {}, rest.join('.'), value);
  if (value === undefined || (object(value) && !Object.keys(value).length)) delete next[key];
  else next[key] = value;
  return next;
}
const visible = (f: Field, read: (key: string) => unknown) => Object.entries(f.when ?? {}).every(([k, list]) => list.includes(read(k)));

export function inspectForm(form: ConfigForm, raw: string, options = '') {
  let data: Obj = {};
  const read = (path: string) => get(data, path) ?? get(form.defaults, path);
  const errors: string[] = [];
  try {
    const parsed: unknown = raw.trim() ? JSON.parse(raw) : {};
    if (!object(parsed)) throw Error('请填写 JSON 对象');
    data = {...parsed};
    for (const part of options.split(',').filter(Boolean)) {
      const [key, value] = part.trim().split('=');
      if (!form.legacyKeys?.includes(key)) throw Error('无法识别旧参数，请先检查插件版本');
      if (value !== 'inherit') data[key] = value === 'true' ? true : value === 'false' ? false : value;
    }
    for (const a of form.aliases ?? []) if (get(data, a.path) === a.value) {
      data = put(data, a.path, undefined);
      if (data[a.toggle] === undefined) data[a.toggle] = true;
    }
    const verify = (o: Obj, defaults: Obj, prefix = '') => {
      for (const [k, v] of Object.entries(o)) {
        const def = defaults[k];
        if (!Object.prototype.hasOwnProperty.call(defaults, k) || v === null || typeof v !== typeof def || Array.isArray(v) !== Array.isArray(def))
          throw Error(`未知字段或类型错误：${prefix}${k}`);
        if (object(v) && object(def)) verify(v, def, `${prefix}${k}.`);
      }
    };
    verify(data, form.defaults);
    for (const group of form.groups) for (const f of group.fields) {
      const v = read(f.path);
      if (f.required && visible(f, read) && (!v || (Array.isArray(v) && !v.length))) errors.push(`请填写${f.label}`);
      if (f.kind === 'number' && (typeof v !== 'number' || !Number.isSafeInteger(v) || v < (f.min ?? -Infinity) || v > (f.max ?? Infinity))) errors.push(`${f.label}超出范围或不是整数`);
      if (f.choices && (Array.isArray(v) ? v : [v]).some(x => !f.choices!.includes(String(x)))) errors.push(`${f.label}包含无效选项`);
    }
  } catch (e) {
    return {data, read, errors: [e instanceof SyntaxError ? '配置不是有效的 JSON' : (e as Error).message], broken: true};
  }
  return {data, read, errors, broken: false};
}

export function parseProviderConfig(raw: string, form?: ConfigForm) {
  if (!form) return JSON.parse(raw);
  const {data, errors} = inspectForm(form, raw);
  if (errors.length) throw Error(errors[0]);
  return data;
}

const titles: Record<string,string> = {off:'关闭', fixed:'固定', adaptive:'自适应', passthrough:'跟随请求', latest:'仅最新', all:'全部', system_end:'系统提示词末尾', last_user_cer:'最新用户消息 CER', cot:'CoT 思维', body:'正文'};
export function GroupedPluginForm({form, raw, disabled, options, onChange}: {
  form: ConfigForm; raw: string; disabled: boolean; options: string; onChange: (text: string) => void;
}) {
  const {data, read, errors, broken} = inspectForm(form, raw, options);
  function set(f: Field, v: unknown) {
    const next = put(data, f.path, JSON.stringify(v) === JSON.stringify(get(form.defaults, f.path)) ? undefined : v);
    onChange(Object.keys(next).length ? JSON.stringify(next, null, 2) : '');
  }
  function render(f: Field) {
    if (!visible(f, read)) return null;
    const v = read(f.path);
    const label = {'aria-label': f.label};
    const selected = Array.isArray(v) ? v as string[] : [];
    return <div key={f.path} className="pg-field" data-kind={f.kind}>
      <span>{f.label}{get(data, f.path) !== undefined && <small>已覆盖</small>}</span>
      {f.kind === 'switch' ? <button {...label} type="button" className="plane-switch" role="switch" aria-checked={!!v} onClick={() => set(f,!v)}><span /></button>
        : f.kind === 'select' ? <select {...label} value={String(v)} onChange={e => set(f,e.target.value)}>{f.choices?.map(x => <option key={x} value={x}>{titles[x] ?? x}</option>)}</select>
        : f.kind === 'multi' ? <div>{f.choices?.map(x => <label key={x}><input type="checkbox" checked={selected.includes(x)} onChange={e => set(f,e.target.checked ? [...selected,x] : selected.filter(i => i !== x))}/>{x}</label>)}</div>
        : f.kind === 'textarea' ? <textarea {...label} rows={5} spellCheck={false} value={String(v)} onChange={e => set(f,e.target.value)}/>
        : f.kind === 'number' ? <input {...label} type="number" key={String(v)} defaultValue={Number(v)} min={f.min} max={f.max} step={1} onBlur={e => {
          if (e.target.value === '') e.target.value = String(v);
          else if (e.target.valueAsNumber !== v) set(f,e.target.valueAsNumber);
        }}/>
        : <input {...label} value={String(v)} onChange={e => set(f,e.target.value)}/>}
      {f.hint && <p>{f.hint}</p>}
    </div>;
  }
  return <fieldset className="pg-form" disabled={disabled}>
    <div className="pg-bar"><strong>{raw.trim() || options ? '自定义配置' : '原版默认配置'}</strong>
      <button type="button" onClick={() => { if (window.confirm('清除此插件的全部覆盖项和提示词，恢复原版默认？其他渠道设置不会改变。')) onChange(''); }}>恢复原版默认</button></div>
    {options && <p>已合并旧快捷参数，编辑后将统一保存为渠道 JSON。</p>}
    {!broken && form.groups.map(group => <details key={group.title}><summary>{group.title}</summary>{group.fields.map(render)}</details>)}
    {errors.length > 0 && <p role="alert" aria-invalid="true">{errors.join('；')}</p>}
    <details className="pg-json"><summary>高级 JSON · 仅覆盖项</summary>
      <textarea rows={9} aria-label="高级 JSON" aria-invalid={!!errors.length} spellCheck={false}
        value={options && !broken ? JSON.stringify(data,null,2) : raw} placeholder="{}" onChange={e => onChange(e.target.value)}/>
    </details>
  </fieldset>;
}
