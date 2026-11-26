# Donnees

`mvtec_ad/` est une **junction Windows** vers `..\..\data\raw`
(c'est-a-dire `C:\Users\chaim\Documents\PATCH_CORE_PROJECT\data\raw`).

Les images ne sont pas versionnees (licence MVTec non commerciale).

Si la junction est absente, la recreer depuis la racine du projet :

```powershell
cmd /c mklink /J data\mvtec_ad ..\data\raw
```

Verification rapide :

```powershell
Get-ChildItem data\mvtec_ad\bottle\train\good | Measure-Object
```
