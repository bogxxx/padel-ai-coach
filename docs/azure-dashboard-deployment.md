# Azure dashboard deployment

Static HTML dashboards from `output/` can be hosted on **Azure Blob Storage static website**. This avoids containers, App Service plans, or any server-side runtime — files are served directly from storage at near-zero cost.

## Prerequisites

- [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) (`az`) on `PATH`
- An Azure subscription with permission to create or write to a Storage Account
- Pipeline output in `output/` (run the full pipeline first, or at minimum S6/S7)

## Infrastructure

The project currently uses resources in the `rg-cvscore-streamlit` resource group (Sweden Central):

| Resource | Type | Purpose |
|----------|------|---------|
| `stcvscorefiles` | Storage Account (StorageV2) | Static website hosting for dashboards |
| `cae-cvscore` | Container Apps Environment | Streamlit apps (separate from dashboards) |
| `ca-cvscore` / `cvscore` | Container Apps | Streamlit CV score apps |
| `cvscorestrlitbk2026` | Container Registry | Docker images for Container Apps |

Dashboards are served from `stcvscorefiles` with static website hosting enabled. The static website endpoint is:

```
https://stcvscorefiles.z1.web.core.windows.net/
```

## Quick deploy (existing storage account)

### 1. Authenticate

```powershell
az login --tenant "8b87af7d-8647-4dc7-8df4-5f69a2011bb5" --scope "https://management.core.windows.net//.default"
```

### 2. Get the storage account key

```powershell
$key = az storage account keys list `
  --account-name stcvscorefiles `
  --resource-group rg-cvscore-streamlit `
  --query "[0].value" --output tsv
```

> **Note:** This requires the `Microsoft.Storage/storageAccounts/listKeys/action` permission, or the **Storage Account Contributor** role on the storage account. If you get an authorization error, ask your subscription owner to assign the role, or activate it via PIM (Privileged Identity Management) if applicable.

### 3. Upload HTML files

```powershell
az storage blob upload-batch `
  --account-name stcvscorefiles `
  --account-key $key `
  --destination '$web' `
  --source output `
  --pattern "*.html" `
  --content-type "text/html" `
  --overwrite
```

### 4. Upload evidence images

```powershell
az storage blob upload-batch `
  --account-name stcvscorefiles `
  --account-key $key `
  --destination '$web' `
  --source output `
  --pattern "evidence/**/*.jpg" `
  --content-type "image/jpeg" `
  --overwrite
```

### 5. Verify

Open the master dashboard in a browser:

```
https://stcvscorefiles.z1.web.core.windows.net/dashboard_master.html
```

All inter-dashboard links use relative paths, so navigation between the master, per-video, and coaching dashboards works without any URL rewriting.

## Published files

After upload, the `$web` container should contain:

| Blob path | Description |
|-----------|-------------|
| `dashboard_master.html` | Master report (index document) |
| `dashboard_video_00.html` | Video 0: Biomechanical X-Ray |
| `dashboard_video_01.html` | Video 1: Stroke DNA Profiler |
| `dashboard_video_02.html` | Video 2: Ball Flight Control |
| `coaching_dashboard.html` | Combined CV pipeline report |
| `coaching_dashboard_video_00.html` | V0 CV pipeline report |
| `coaching_dashboard_video_01.html` | V1 CV pipeline report |
| `coaching_dashboard_video_02.html` | V2 CV pipeline report |
| `evidence/video_00/*.jpg` | V0 evidence frames (5 images) |
| `evidence/video_01/*.jpg` | V1 evidence frames (5 images) |
| `evidence/video_02/*.jpg` | V2 evidence frames (5 images) |

## Setting up a new storage account from scratch

If `stcvscorefiles` is unavailable or you need a fresh deployment target:

### 1. Create the storage account

```powershell
az storage account create `
  --name <account-name> `
  --resource-group rg-cvscore-streamlit `
  --location swedencentral `
  --sku Standard_LRS `
  --kind StorageV2
```

Account names must be globally unique, 3–24 lowercase letters/digits only.

### 2. Enable static website hosting

```powershell
$key = az storage account keys list `
  --account-name <account-name> `
  --resource-group rg-cvscore-streamlit `
  --query "[0].value" --output tsv

az storage blob service-properties update `
  --account-name <account-name> `
  --account-key $key `
  --static-website `
  --index-document "dashboard_master.html" `
  --404-document "dashboard_master.html"
```

This creates the `$web` blob container and enables the static website endpoint.

### 3. Upload files

Follow steps 3–5 from [Quick deploy](#quick-deploy-existing-storage-account), replacing `stcvscorefiles` with your account name.

### 4. Get the endpoint URL

```powershell
az storage account show `
  --name <account-name> `
  --resource-group rg-cvscore-streamlit `
  --query "primaryEndpoints.web" --output tsv
```

## Permissions troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `does not have authorization to perform action listKeys` | Missing Storage Account Contributor role | Assign via Portal > Storage Account > Access Control (IAM), or activate via PIM |
| `The specified container does not exist` | Static website not enabled (no `$web` container) | Run `az storage blob service-properties update --static-website ...` |
| `AADSTS70043: The refresh token has expired` | Azure CLI token expired | Run `az logout` then `az login ...` |
| `AADSTS53003: Access has been blocked by Conditional Access` | Graph API scope blocked by tenant policy | Use `--scope "https://management.core.windows.net//.default"` when logging in |

## Cost

Azure Blob Storage static website hosting costs are minimal for this use case:

- **Storage**: ~0.5 MB total (8 HTML + 15 JPEGs) — effectively $0/month
- **Bandwidth**: LRS read operations — $0.004 per 10,000 requests
- **No compute cost**: no App Service plan, no container runtime

## Custom domain (optional)

To serve dashboards under a custom domain instead of `*.z1.web.core.windows.net`:

1. Add a CNAME record pointing to the static website endpoint
2. Configure the custom domain on the storage account:
   ```powershell
   az storage account update `
     --name stcvscorefiles `
     --custom-domain <your-domain>
   ```
3. For HTTPS on a custom domain, front the storage account with **Azure CDN** or **Azure Front Door** and configure a managed certificate
